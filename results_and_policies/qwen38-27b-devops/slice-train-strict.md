train: 48 DevOps items, 520 other items (min confidence 1)

  gold severity DevOps: {1: 20, 2: 2, 3: 15, 4: 10, 5: 1}
  gold severity rest  : {1: 245, 2: 31, 3: 112, 4: 126, 5: 6}

| System | Slice | n | ST1 MAE ↓ | ST2a ↑ | ST2b ↑ | ST3* ↑ | MAE gap p |
|---|---|---|---|---|---|---|---|
| v4 (in-sample) | DevOps | 48 | 0.292 [0.167, 0.438] | 0.858 | 0.781 | 0.774 | 0.656 |
| v4 (in-sample) | rest | 520 | 0.248 [0.210, 0.290] | 0.852 | 0.748 | 0.640 |  |
| v5 (in-sample) | DevOps | 48 | 0.292 [0.167, 0.438] | 0.868 | 0.781 | 0.856 | 0.656 |
| v5 (in-sample) | rest | 520 | 0.248 [0.210, 0.290] | 0.871 | 0.748 | 0.631 |  |
| S2b (OOF) | DevOps | 48 | 0.333 [0.188, 0.479] | 0.833 | 0.656 | 0.692 | 0.345 |
| S2b (OOF) | rest | 520 | 0.254 [0.213, 0.298] | 0.860 | 0.751 | 0.707 |  |
| judge+hints | DevOps | 48 | 0.312 [0.188, 0.458] | 0.851 | 0.736 | 0.805 | 0.545 |
| judge+hints | rest | 520 | 0.260 [0.219, 0.306] | 0.834 | 0.720 | 0.660 |  |

*ST3 is against the illustrative-v1 policy on the gold labels; few items per class in a slice.
