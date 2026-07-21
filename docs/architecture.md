# V6-Compact Reboot Architecture Specification

## Overview

The **V6-Compact Reboot** architecture is a clean-slate design for Pokémon TCG AI agents. It shifts away from monolithic, static action predictions and giant legacy scalar vectors towards a compact, dynamic, entity-based Recurrent PPO architecture.

## Core Architectural Pillars

```
+-----------------------------------------------------------------------+
|                       Observation Space (100% Structured)             |
|                                                                       |
|  +---------------------------+     +-------------------------------+  |
|  | Card Entities (Shared)    |     | Dedicated Global Status       |  |
|  | - 12 Field Slots          |     | - Turn Counters & Phase       |  |
|  | - Hand Cards              |     | - Prize Cards State           |  |
|  | - Discard Pile & Deck     |     | - Active Conditions / Counters|  |
|  +-------------+-------------+     +---------------+---------------+  |
|                |                                   |                  |
+----------------|-----------------------------------|------------------+
                 |                                   |
                 v                                   v
+-----------------------------------------------------------------------+
|                    Shared Encoders & Embedding Layers                 |
+-----------------------------------------------------------------------+
                                   |
                                   v
+-----------------------------------------------------------------------+
|                        256-Unit LSTM Recurrent PPO                    |
|                (Actor Head & Critic Head ~4.8M Parameters)            |
+-----------------------------------------------------------------------+
                                   |
                                   v
+-----------------------------------------------------------------------+
|                 Dynamic Action Evaluation (Max 66 Slots)              |
|        - 65 Engine Options (Shared Weight Scoring) + 1 STOP Action    |
|        - Strict Action Masking (P1 & P2 Dual-Perspective)             |
+-----------------------------------------------------------------------+
```

### 1. Zero Legacy Vector Policy
- **No Technical Debt**: The old 1,500-scalar legacy vector is completely eliminated.
- **Completeness**: All gameplay state elements are represented as explicit entities or dedicated global status tensors.

### 2. Dynamic & Compact Action Representation
- Rather than predicting over thousands of potential static actions, the agent scores up to **65 legal option candidates** plus **1 STOP action** (total 66 slots).
- Options are encoded via a shared option encoder, allowing cross-option generalization and scaling to variable decision trees.
- Strict action masking guarantees illegal options receive zero probability mass.

### 3. Compact Recurrent Model
- **Actor Network**: Shared Encoders -> 1-layer 256-unit LSTM -> Action Policy Head.
- **Critic Network**: Shared Encoders -> 1-layer 256-unit LSTM -> Value Head.
- Total parameter count is capped at ~4.8M, maximizing throughput and enabling parallel training across large opponent leagues.

### 4. Evaluation & League Architecture
- **Arena**: Rapid iteration and regression checks.
- **Validation League**: Model selection, gating checkpoint promotions.
- **Final Holdout**: Untouched evaluation set for final performance benchmarks.
- **PFSP-lite**: Historical checkpoint sampling combined with rule-based anchor bots.
