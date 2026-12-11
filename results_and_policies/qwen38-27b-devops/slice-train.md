train: 60 DevOps items, 508 other items (min confidence 1)

  gold severity DevOps: {1: 20, 2: 3, 3: 19, 4: 16, 5: 2}
  gold severity rest  : {1: 245, 2: 30, 3: 108, 4: 120, 5: 5}

| System | Slice | n | ST1 MAE ↓ | ST2a ↑ | ST2b ↑ | ST3* ↑ | MAE gap p |
|---|---|---|---|---|---|---|---|
| v4 (in-sample) | DevOps | 60 | 0.333 [0.217, 0.450] | 0.861 | 0.728 | 0.751 | 0.220 |
| v4 (in-sample) | rest | 508 | 0.242 [0.203, 0.281] | 0.851 | 0.754 | 0.642 |  |
| v5 (in-sample) | DevOps | 60 | 0.333 [0.217, 0.450] | 0.869 | 0.728 | 0.836 | 0.220 |
| v5 (in-sample) | rest | 508 | 0.242 [0.203, 0.281] | 0.871 | 0.754 | 0.633 |  |
| S2b (OOF) | DevOps | 60 | 0.367 [0.250, 0.500] | 0.858 | 0.628 | 0.682 | 0.086 |
| S2b (OOF) | rest | 508 | 0.248 [0.205, 0.291] | 0.858 | 0.756 | 0.710 |  |
| judge+hints | DevOps | 60 | 0.400 [0.267, 0.550] | 0.872 | 0.692 | 0.764 | 0.022 |
| judge+hints | rest | 508 | 0.248 [0.205, 0.287] | 0.831 | 0.724 | 0.664 |  |

*ST3 is against the illustrative-v1 policy on the gold labels; few items per class in a slice.
