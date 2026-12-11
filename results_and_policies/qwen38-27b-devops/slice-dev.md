dev: 13 DevOps items, 130 other items (min confidence 1)

  gold severity DevOps: {1: 5, 2: 0, 3: 3, 4: 3, 5: 2}
  gold severity rest  : {1: 61, 2: 8, 3: 29, 4: 32, 5: 0}

| System | Slice | n | ST1 MAE ↓ | ST2a ↑ | ST2b ↑ | ST3* ↑ | MAE gap p |
|---|---|---|---|---|---|---|---|
| v4 | DevOps | 13 | 0.385 [0.154, 0.615] | 0.885 | 0.692 | 0.441 | 0.347 |
| v4 | rest | 130 | 0.231 [0.154, 0.315] | 0.845 | 0.735 | 0.571 |  |
| v5 | DevOps | 13 | 0.385 [0.154, 0.615] | 0.962 | 0.692 | 0.578 | 0.347 |
| v5 | rest | 130 | 0.231 [0.154, 0.315] | 0.846 | 0.735 | 0.702 |  |
| S2b | DevOps | 13 | 0.385 [0.154, 0.615] | 0.962 | 0.769 | 0.578 | 0.149 |
| S2b | rest | 130 | 0.192 [0.131, 0.269] | 0.836 | 0.765 | 0.852 |  |
| judge+hints | DevOps | 13 | 0.308 [0.077, 0.538] | 0.885 | 0.756 | 0.585 | 0.745 |
| judge+hints | rest | 130 | 0.254 [0.177, 0.331] | 0.863 | 0.756 | 0.733 |  |

*ST3 is against the illustrative-v1 policy on the gold labels; few items per class in a slice.
