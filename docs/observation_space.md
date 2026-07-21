# Relational Observation Space Specification

## Overview

The observation space uses a **100% structured relational encoding**, matching the native `GetV6Observation` engine encoder (`RelationalObservation.cpp`). It captures all in-game entities, option candidate features, global game status, and privileged auxiliary targets for representation learning.

## Relational Components & Tensor Specs

### 1. Board Entity Tensors (`12 Entity Slots`: Active P1, Bench 1..5 P1, Active P2, Bench 1..5 P2)
- **`entity_ids`**: `(12,)` — Card IDs of all 12 Pokémon slots.
- **`entity_features`**: `(12, 36)` — 36 dense relational features per slot:
  - `[0]`: Present/Active entity flag (1.0 if exists)
  - `[1]`: Relative player (0 = us, 1 = opponent)
  - `[2]`: Is Active position (1.0 for Active, 0.0 for Bench)
  - `[3]`: Bench position normalized (`0.0` to `1.0`)
  - `[4]`: Current HP normalized (`hp / 400.0`)
  - `[5]`: Max HP normalized (`max_hp / 400.0`)
  - `[6]`: Damage normalized (`(max_hp - hp) / 400.0`)
  - `[7]`: Appeared / played this turn flag
  - `[8..19]`: Attached energy counts per EnergyType (12 energy types)
  - `[20]`: Total attached energy count (`size / 8.0`)
  - `[21]`: Tool attached flag (1.0 if tool equipped)
  - `[22]`: Pre-evolutions count (`size / 3.0`)
  - `[23]`: Retreat cost normalized (`retreat_cost / 5.0`)
  - `[24]`: Retreat deficit normalized (`max(0, retreat_cost - attached_energies) / 5.0`)
  - `[25..26]`: Attack 1 & 2 energy deficits (`deficit / 5.0`)
  - `[27..28]`: Attack 1 & 2 ready flags (1.0 if deficit == 0)
  - `[29]`: Is Poisoned (Active slot)
  - `[30]`: Is Burned (Active slot)
  - `[31]`: Is Asleep (Active slot)
  - `[32]`: Is Paralyzed (Active slot)
  - `[33]`: Is Confused (Active slot)
  - `[34]`: Retreat Available flag (our Active slot)
  - `[35]`: Number of attacks (`attacks.size() / 2.0`)
- **`entity_tool_ids`**: `(12,)` — Card IDs of attached tool cards per slot.
- **`entity_pre_evolution_ids`**: `(12, 3)` — Card IDs of up to 3 pre-evolutions per slot.
- **`entity_energy_card_ids`**: `(12, 8)` — Card IDs of up to 8 attached energy cards per slot.

### 2. Card ID Arrays
- **`hand_ids`**: `(24,)` — Card IDs in hand (up to 24).
- **`discard_ids`**: `(60,)` — Top 30 discard pile card IDs for P1 & P2.
- **`prize_ids`**: `(12,)` — Revealed prize card IDs (6 for P1, 6 for P2).
- **`revealed_ids`**: `(120,)` — Revealed card IDs from deck search or looking.
- **`search_ids`**: `(60,)` — Deck search card IDs.
- **`looking_ids`**: `(60,)` — Looking area card IDs.
- **`own_deck_ids`**: `(60,)` — Known starting deck card IDs.
- **`context_card_ids`**: `(3,)` — Context card, effect card, and active stadium card.
- **`log_card_ids`**: `(10,)` — Recent 5 pairs of `(card_id, target_card_id)` from action logs.

### 3. Option Candidates & Features (65 Legal Options + 1 STOP Action)
- **`option_card_ids`**: `(65,)` — Card ID per option.
- **`option_attack_ids`**: `(65,)` — Attack ID per option.
- **`option_types`**: `(65,)` — Option type enum.
- **`option_areas`**: `(65,)` — Option zone area.
- **`option_features`**: `(65, 21)` — 21 candidate features:
  - `[0]`: Relative targeting player
  - `[1]`: Card/option index (`index / 60.0`)
  - `[2]`: In-play target index (`in_play_index / 5.0`)
  - `[3]`: Parameter number (`number / 60.0`)
  - `[4]`: Parameter count (`count / 60.0`)
  - `[5]`: Pending selection flag
  - `[6]`: Has card ID flag
  - `[7]`: Has attack ID flag
  - `[8]`: Printed attack damage (`printed_damage / 400.0`)
  - `[9]`: Adjusted attack damage after weakness/resistance (`adjusted_damage / 400.0`)
  - `[10]`: Target active HP (`target_hp / 400.0`)
  - `[11]`: Knockout flag (1.0 if adjusted_damage >= target_hp)
  - `[12]`: Prize cards reward from KO (`prizes / 3.0`)
  - `[13]`: Target is EX / MegaEX flag
  - `[14]`: Knockout wins game flag
  - `[15]`: Remaining prizes after KO (`remaining_prizes / 6.0`)
  - `[16]`: Prize trade delta
  - `[17]`: Prize trade efficiency
  - `[18]`: Total options ratio (`option_count / 65.0`)
  - `[19]`: Same type count ratio (`same_type_count / 65.0`)
  - `[20]`: Same card count ratio (`same_card_count / 4.0`)
- **`action_mask`**: `(66,)` — Binary mask (1 for valid options/STOP, 0 for padding/invalid).

### 4. Dedicated Global Status Tensor (`global_status`)
- **`global_status`**: `(64,)` — Game phase, turn counter, first player flag, supporter/stadium/energy played flags, retreated flag, deck/hand/bench/trash sizes, active status conditions, select context metrics.

### 5. Privileged Auxiliary Targets (Representation Learning)
- **`aux_target`**: `(2000,)` — Opponent hidden deck card distribution.
- **`aux_own_deck_ids`**: `(60,)` — Exact remaining deck card order.
- **`aux_own_prize_ids`**: `(6,)` — Exact own prize card IDs.
- **`aux_opponent_hand_ids`**: `(24,)` — Exact opponent hand card IDs.
- **`aux_opponent_deck_ids`**: `(60,)` — Exact opponent deck card IDs.
- **`aux_opponent_prize_ids`**: `(6,)` — Exact opponent prize card IDs.
