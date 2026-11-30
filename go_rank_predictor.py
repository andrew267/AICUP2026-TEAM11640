from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


MOVE_RE = re.compile(r";([BW])\[([a-s]{0,2})\]")
LETTERS = "abcdefghijklmnopqrs"
BOARD_SIZE = 19
MAX_SEQ_LEN = 260


def parse_moves(sgf: str) -> list[tuple[str, int, int]]:
    moves: list[tuple[str, int, int]] = []
    for color, coord in MOVE_RE.findall(str(sgf)):
        if len(coord) != 2:
            moves.append((color, -1, -1))
            continue
        x = LETTERS.find(coord[0])
        y = LETTERS.find(coord[1])
        moves.append((color, x, y))
    return moves


def quadrant(x: int, y: int) -> int:
    return (x >= 9) * 2 + (y >= 9)


def edge_distance(x: int, y: int) -> int:
    return min(x, y, BOARD_SIZE - 1 - x, BOARD_SIZE - 1 - y)


def sgf_features(row: pd.Series) -> dict[str, float]:
    moves = parse_moves(row["sgf_content"])
    player_color = str(row.get("color", "B"))
    feats: dict[str, float] = {
        "color_is_black": float(player_color == "B"),
        "n_moves": len(moves),
        "n_passes": sum(x < 0 or y < 0 for _, x, y in moves),
    }

    board_player = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    board_opp = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    xs: list[int] = []
    ys: list[int] = []
    player_xs: list[int] = []
    player_ys: list[int] = []
    edge_dists: list[int] = []
    player_edge_dists: list[int] = []
    phase_names = ("open", "mid", "late")
    phase_bins = (60, 160, 10_000)

    for phase in phase_names:
        feats[f"{phase}_player_moves"] = 0.0
        feats[f"{phase}_opp_moves"] = 0.0
        for q in range(4):
            feats[f"{phase}_q{q}_player"] = 0.0
            feats[f"{phase}_q{q}_opp"] = 0.0
        for d in range(5):
            feats[f"{phase}_edge{d}_player"] = 0.0
            feats[f"{phase}_edge{d}_opp"] = 0.0

    last_x = last_y = None
    jumps: list[float] = []
    player_jumps: list[float] = []

    for i, (stone_color, x, y) in enumerate(moves):
        if x < 0 or y < 0:
            continue
        is_player = stone_color == player_color
        phase = phase_names[next(j for j, bound in enumerate(phase_bins) if i < bound)]
        who = "player" if is_player else "opp"

        feats[f"{phase}_{who}_moves"] += 1.0
        feats[f"{phase}_q{quadrant(x, y)}_{who}"] += 1.0
        feats[f"{phase}_edge{min(edge_distance(x, y), 4)}_{who}"] += 1.0

        if is_player:
            board_player[y, x] = 1.0
            player_xs.append(x)
            player_ys.append(y)
            player_edge_dists.append(edge_distance(x, y))
        else:
            board_opp[y, x] = 1.0

        xs.append(x)
        ys.append(y)
        edge_dists.append(edge_distance(x, y))
        if last_x is not None:
            dist = math.hypot(x - last_x, y - last_y)
            jumps.append(dist)
            if is_player:
                player_jumps.append(dist)
        last_x, last_y = x, y

    def add_stats(prefix: str, values: list[float]) -> None:
        arr = np.asarray(values, dtype=np.float32)
        if arr.size == 0:
            for stat in ("mean", "std", "min", "max"):
                feats[f"{prefix}_{stat}"] = 0.0
            return
        feats[f"{prefix}_mean"] = float(arr.mean())
        feats[f"{prefix}_std"] = float(arr.std())
        feats[f"{prefix}_min"] = float(arr.min())
        feats[f"{prefix}_max"] = float(arr.max())

    add_stats("x", xs)
    add_stats("y", ys)
    add_stats("player_x", player_xs)
    add_stats("player_y", player_ys)
    add_stats("edge", edge_dists)
    add_stats("player_edge", player_edge_dists)
    add_stats("jump", jumps)
    add_stats("player_jump", player_jumps)

    for idx, value in enumerate(board_player.ravel()):
        feats[f"board_p_{idx}"] = float(value)
    for idx, value in enumerate(board_opp.ravel()):
        feats[f"board_o_{idx}"] = float(value)

    for i in range(MAX_SEQ_LEN):
        if i < len(moves) and moves[i][1] >= 0:
            stone_color, x, y = moves[i]
            feats[f"seq_{i}_x"] = x / 18.0
            feats[f"seq_{i}_y"] = y / 18.0
            feats[f"seq_{i}_is_player"] = float(stone_color == player_color)
        else:
            feats[f"seq_{i}_x"] = -1.0
            feats[f"seq_{i}_y"] = -1.0
            feats[f"seq_{i}_is_player"] = -1.0
    return feats


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    needed = {"color", "sgf_content"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    feats = [sgf_features(row) for _, row in df.iterrows()]
    return pd.DataFrame(feats).fillna(0.0)


def make_model(model_name: str, n_classes: int, seed: int):
    if model_name in {"xgb", "ensemble"}:
        try:
            from xgboost import XGBClassifier

            xgb = XGBClassifier(
                objective="multi:softprob" if n_classes > 2 else "binary:logistic",
                n_estimators=900,
                max_depth=4,
                learning_rate=0.035,
                subsample=0.9,
                colsample_bytree=0.75,
                reg_lambda=4.0,
                reg_alpha=0.05,
                min_child_weight=2,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=seed,
                n_jobs=-1,
            )
            if model_name == "xgb":
                return xgb
        except Exception as exc:
            print(f"XGBoost unavailable, falling back to sklearn models: {exc}")

    hgb = make_pipeline(
        StandardScaler(),
        HistGradientBoostingClassifier(
            learning_rate=0.045,
            max_iter=500,
            l2_regularization=0.08,
            random_state=seed,
        ),
    )
    if model_name != "ensemble":
        return hgb

    et = ExtraTreesClassifier(
        n_estimators=700,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    estimators = [("hgb", hgb), ("et", et)]
    if "xgb" in locals():
        estimators.append(("xgb", xgb))
    return VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)


def infer_submission_id(test: pd.DataFrame, sample_submission: pd.DataFrame | None) -> pd.DataFrame:
    if sample_submission is not None:
        return sample_submission.iloc[:, :1].copy()
    for col in ("id", "game_id", "player_id"):
        if col in test.columns:
            return test[[col]].copy()
    return pd.DataFrame({"id": np.arange(len(test))})


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Go player rank from SGF records.")
    parser.add_argument("--train", default="sample_train_A.csv")
    parser.add_argument("--test", default=None)
    parser.add_argument("--sample-submission", default=None)
    parser.add_argument("--output", default="outputs/go_rank_submission.csv")
    parser.add_argument("--model", choices=["xgb", "sklearn", "ensemble"], default="ensemble")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    if "rank" not in train.columns:
        raise ValueError("Training file must contain a rank column.")
    if train["rank"].nunique() < 2:
        print("Only one rank class is present, so validation/training a real classifier is not meaningful.")
        print(train["rank"].value_counts().to_string())
        X_smoke = build_features(train)
        print(f"Feature smoke test OK: {X_smoke.shape[0]} rows, {X_smoke.shape[1]} features.")
        return

    print("Extracting train features...")
    X = build_features(train)
    le = LabelEncoder()
    y = le.fit_transform(train["rank"].astype(str))

    min_class = int(pd.Series(y).value_counts().min())
    n_splits = max(2, min(5, min_class))
    model = make_model(args.model, len(le.classes_), args.seed)
    if min_class >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=1)
        print(f"CV accuracy ({n_splits} folds): {scores.mean():.5f} +/- {scores.std():.5f}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.18, stratify=y, random_state=args.seed
    )
    model.fit(X_train, y_train)
    pred_val = model.predict(X_val)
    print(f"Holdout accuracy: {accuracy_score(y_val, pred_val):.5f}")
    print(f"Holdout macro F1: {f1_score(y_val, pred_val, average='macro'):.5f}")

    print("Fitting final model...")
    model = make_model(args.model, len(le.classes_), args.seed)
    model.fit(X, y)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": args.model,
        "classes": le.classes_.tolist(),
        "n_train": int(len(train)),
        "n_features": int(X.shape[1]),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.test:
        test = pd.read_csv(args.test)
        sample_sub = pd.read_csv(args.sample_submission) if args.sample_submission else None
        print("Extracting test features...")
        X_test = build_features(test)
        pred = le.inverse_transform(model.predict(X_test))
        submission = infer_submission_id(test, sample_sub)
        label_col = "rank"
        if sample_sub is not None and len(sample_sub.columns) >= 2:
            label_col = sample_sub.columns[1]
        submission[label_col] = pred
        submission.to_csv(out_path, index=False)
        print(f"Wrote {out_path}")
    else:
        print("No --test provided; final model was trained but no submission was written.")
        print(f"Wrote metadata to {out_path.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
