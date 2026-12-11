dev: 8 DevOps items, 135 other items (min confidence 1)

  gold severity DevOps: {1: 4, 2: 0, 3: 3, 4: 0, 5: 1}
  gold severity rest  : {1: 62, 2: 8, 3: 29, 4: 35, 5: 1}

| System | Slice | n | ST1 MAE ↓ | ST2a ↑ | ST2b ↑ | ST3* ↑ | MAE gap p |
|---|---|---|---|---|---|---|---|
| v4 | DevOps | 8 | 0.500 [0.250, 0.875] | 0.938 | 0.750 | 0.308 | 0.116 |
| v4 | rest | 135 | 0.230 [0.156, 0.311] | 0.843 | 0.730 | 0.564 |  |
| v5 | DevOps | 8 | 0.500 [0.250, 0.875] | 0.938 | 0.750 | 0.308 | 0.116 |
| v5 | rest | 135 | 0.230 [0.156, 0.311] | 0.852 | 0.730 | 0.703 |  |
| S2b | DevOps | 8 | 0.500 [0.250, 0.875] | 0.938 | 0.875 | 0.308 | 0.054 |
| S2b | rest | 135 | 0.193 [0.133, 0.267] | 0.842 | 0.759 | 0.853 |  |
| judge+hints | DevOps | 8 | 0.500 [0.250, 0.875] | 0.812 | 0.917 | 0.470 | 0.192 |
| judge+hints | rest | 135 | 0.244 [0.163, 0.326] | 0.868 | 0.747 | 0.735 |  |

*ST3 is against the illustrative-v1 policy on the gold labels; few items per class in a slice.
