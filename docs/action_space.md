# Dynamic Action Space & Action Masking Specification

## Overview

The V6-Compact Reboot uses a **dynamic, candidate-scoring action space** capped at **66 action slots**:
- **Slots 0..64**: Dynamic engine legal options (up to 65 legal choices per decision step).
- **Slot 65**: STOP / Pass action (ending phase or turn).

## Dynamic Option Scoring

Instead of predicting an index in a fixed, huge action array (e.g. 5,000+ static actions), the environment provides:
1. **Option Candidate Features**: An array of shape `(K, D_opt)` for `K <= 65` legal options.
2. **Action Mask**: Binary mask of shape `(66,)` indicating valid slots (`1` for valid option/STOP, `0` for invalid/padding).

### Shared Weight Option Scorer
For each legal option $k \in \{0, \dots, K-1\}$:
$$ \text{Score}_k = f_{\text{scorer}}(\text{LSTM\_State}, \text{Option\_Embedding}_k) $$

The probabilities over all 66 slots are computed via a masked Softmax:
$$ P(\text{Action} = i) = \frac{\exp(\text{Score}_i) \cdot \text{Mask}_i}{\sum_{j} \exp(\text{Score}_j) \cdot \text{Mask}_j} $$

## Action Masking Protocol

- **Dual Perspective**: Masking is computed independently for Player 1 and Player 2 turns based on current active player's legal options.
- **Padding**: If legal options count $K < 65$, unused option slots $K..64$ are masked out (`Mask = 0`).
- **STOP Action**: Slot 65 is enabled only when passing/stopping is a legal move by engine rules.
