# TEAM_11640 final reproducibility package

丁俊齊 / 611221407. Final model release: 2026-11-24.

## Download the model weights first

After cloning this repository, run:

```powershell
python download_weights.py
```

The helper reads this repository's origin URL and downloads `weights.zip` from the `final-20261124` Release. It verifies the archive and every model file using SHA-256 and restores the original paths. If you downloaded GitHub's source ZIP instead of cloning, supply `--url https://github.com/OWNER/REPOSITORY/releases/download/final-20261124/weights.zip`, or download the Release asset manually and run `python download_weights.py --archive PATH/weights.zip`.

Install the environment:

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-final.lock
```

Official competition data must be downloaded separately; it is not redistributed here. The original baseline notebooks are attributed to AILAB-NDHU/AICup-2026-Tutorial: https://github.com/AILAB-NDHU/AICup-2026-Tutorial . Other Python dependencies retain their respective licenses. No license for the upstream notebooks or competition dataset is granted by this repository.

## Environment and final CSV regeneration

Windows 11, NVIDIA RTX 4070 12 GB, Python 3.12.10, PyTorch 2.7.1+cu128.
Create a clean Python 3.12 environment. Install PyTorch for CUDA 12.8 from its official wheel index, then install requirements-final.lock.
The official-method baseline was separately run with Python 3.10.22; this package freezes the environment used for the final enhanced inference.

Put the downloaded official test files in tests/ at this package root. All 10 question/candidate CSV files plus the two sample CSVs are required.

    python aicup_assignment/final_infer_2026.py --test-dir tests --output-dir regenerated_csv --task both --workers 8 --rank-selection outputs/aicup_final2026/rank_best_release/production_selection.json
    python -m unittest aicup_assignment.test_final_v2 -q

Output: submission_rank.csv (800 rows), submission_player.csv (1600 rows), checks_both.json.
The updated player file includes pub_, priv_, pub2_ and priv2_ (400 each). The new pools contain 600 players with 10 gallery games each.
Never reduce the updated player output to the outdated 800-row requirement.

Frozen weights, normalizers and selection configurations are distributed as weights.zip in the final-20261124 Release; download them before inference. No external pretrained engine or external Go game data are required. No training data or inference caches are included.
manifest.json contains hashes for every supplied repository file. weights_manifest.json records hashes for the separate weight archive and every model file. Input and output hashes are emitted by the inference command.
Selections are frozen: rank uses fixed-color statistical bags (1/21), a color/HD-conditioned CNN (4/21), and deep-feature bags (16/21); original player queries retain V3, new queries use color centering plus the newly fine-tuned few-shot model. A model being newer is not sufficient for adoption.

## Feature extraction and training from scratch

Download official v1.1 training CSVs and put them in go_data/training/. Also put the same v1.1 CSVs in training/ (or use a directory junction); the latter is used to validate and extract HD metadata. Model checkpoints remain separate from caches.

    python aicup_assignment/features.py --data go_data/training --out outputs/aicup_assignment/full_features --workers 8
    python go_recognition_features.py --data go_data/training --output outputs/go_recognition_cache --workers 8
    python aicup_assignment/train.py --task rank --cache outputs/aicup_assignment/full_features --output outputs/aicup_assignment/rank_disjoint_10epochs --protocol disjoint --epochs 10 --batch 256
    python go_rank_competition.py
    python go_rank_set_network.py
    python go_style_metric.py
    python go_neural_recognition.py --seed 777 --epochs 10 --steps 500
    python go_neural_recognition.py --seed 778 --epochs 25 --steps 500 --output outputs/go_neural_recognition_seed778 --defer-test
    python go_rank_handicap.py --data training --output outputs/go_rank_handicap --epochs 50
    python go_rank_hd_cnn.py
    python go_player_v2_final.py
    python go_player_fewshot_train.py
    python go_player_refine_final.py
    python go_rank_calibrate_final.py
    python go_rank_conditioned.py --epochs 12 --games-per-rank 8000
    python go_rank_samecolor.py
    python go_rank_latent_bags.py
    python go_rank_release_best.py --selection outputs/aicup_final2026/rank_latent_bags/production_selection.json
    python aicup_assignment/final_infer_2026.py --test-dir tests --output-dir regenerated_csv --task both --workers 8 --rank-selection outputs/aicup_final2026/rank_best_release/production_selection.json

To retrain, use a separate checkout and remove only the supplied learned model/normalizer files (.pt, .pth, .npz, .npy), retaining the frozen selection JSONs in outputs/. Scripts intentionally reuse completed caches and some saved models. The frozen go_competition_models, go_improve_v2 and go_improve_v3 selection JSONs are supplied to preserve the original validation choices; retraining does not need to reconstruct earlier interactive selection steps. Preserve the recorded seeds and player partitions; use the supplied frozen final configuration for exact final CSV regeneration. Training from scratch on different hardware or library versions is not claimed bit-identical.

## Evidence and limitations

The final technical report documents each task, updated test distribution, ablations, failed HD-XGBoost and D4 trials, train/validation curves, and the distinction between local and official scores.
The novel few-shot model trains only on training players, using ten support games and 1/2/3/5 query games in each episode. Official candidate/query records are inference inputs only. No official answer labels are available or used.
Historical optional code includes the unselected KataGo exploration. Do not run that branch to reproduce these CSVs; the final selections never use it and no KataGo weights are supplied.
This package does not upload anything to AIdea or create a GitHub repository. Final Private scores have been recorded; the official report-upload receipt is still unconfirmed.

## Latest rank experiment

The official query fixes one target color within each question and uses exactly 5/10/15/20 games. Earlier local rank bags mixed colors; historical scores are not interchangeable with the corrected protocol.

The updated fixed-color validation/control is 0.56313 -> 0.63084; the repeatedly inspected second local split is 0.53406 -> 0.61469. These are development results, not official Public/Private scores or an untouched test. D4 and late/snapshot variants raised validation but did not improve the second local split, so they were rejected. Rank inference uses no D4. The final removal of 1.5625% historical-model mass preserved both local predictions.

The frozen CNN produces 850 features per game (722 backbone + 128 conditional). Bag means/stds plus 2764 SGF statistics/HD features form a 4464-dimensional input. The new bag classifier uses Mixup .4, smoothing .05, ordinal loss .5 and EMA .99. The CNN is initialized from this team's official-data checkpoint, not an external model.

Only required inference weights are shipped. Historical XGBoost, MLP and the original 10-epoch CNN must be generated by the above training commands when reproducing the full experiment chain; they are not needed to regenerate the final CSVs. New same-color protocol tests: python -m unittest aicup_assignment.test_final_v2 aicup_assignment.test_rank_samecolor -q.

## Observed official Public scores

User screenshots of the 2026-11-24 17:22 submissions show Rank 0.5993926 (101/173), Player 0.6686789 (98/134). The player score equally averages original/new Public pools and cannot be compared directly to the pre-reset 0.9587227. Private scores are recorded in the final-results section below. These scalar results were recorded after model selection; no official answer labels were used. The CSV association follows conversation context, not a server-provided file hash.

## Final Private results observed 2026-11-27

Rank: 0.5645093, 113/175. Player: 0.6738715, 102/136. Private minus Public: -0.0348833 and +0.0051926, respectively. Rank/number of listed teams is 64.57% and 75.00%; this is a descriptive rank ratio, not a claim about course baseline points. Original and new player pools have equal weight. The original submitted CSVs and learned parameters remain unchanged after observing Private. Only result metadata and reports were updated. The user identified both rows as final rankings; the player evidence additionally displays the selected Private Leaderboard tab.
