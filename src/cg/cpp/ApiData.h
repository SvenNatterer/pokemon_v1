// SPDX-FileCopyrightText: © Pokémon/Nintendo/Creatures/GAME FREAK TM, ®, and character names are trademarks of Nintendo.
// SPDX-License-Identifier: LicenseRef-PTCG-ABC-Competition-Use-Only
// Part of the Pokémon TCG AI Battle Challenge. Provided for Competition use only;
// the full license is in the LICENSES/ folder and incorporates the Competition Rules.
// Competition Rules: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/rules

#pragma once

#include "BattleData.h"
#include "Search.h"

class ApiData : public BattleData {
public:

	int apiDataType = 0; // 1:battle, 2:agent
	int selectCount = 0; // 選択回数
	int preGetSelectCount = -1; // 前にGetBattleDataが呼ばれたときのselectCount
	int initializeError = -1;
	Search search;
	std::vector<int> selected;
	JsonBuilder jsonBuilder;
	BinaryWriter writer;
	BinaryReader reader;
	std::vector<std::u8string> visData;
	int observationLogStart = 0;
	int observationLogEnd = 0;
	int observationPlayer = -1;
};

struct V6ObservationBuffer {
    int entity_ids[12];
    float entity_features[12 * 36];
    int entity_tool_ids[12];
    int entity_pre_evolution_ids[12 * 3];
    int entity_energy_card_ids[12 * 8];
    int hand_ids[24];
    int discard_ids[2 * 30];
    int revealed_ids[120];
    int prize_ids[2 * 6];
    int search_ids[60];
    int looking_ids[60];
    int own_deck_ids[60];
    int context_card_ids[3];
    int log_card_ids[10];
    int option_card_ids[65];
    int option_attack_ids[65];
    int option_types[65];
    int option_areas[65];
    float option_features[65 * 21];

    float vector[1500];
    float aux_target[2000];
    // Privileged training-only targets. These arrays are never consumed by
    // the actor feature extractor and are zero-filled by the public Python
    // observation path used on Kaggle.
    int aux_own_deck_ids[60];
    int aux_own_prize_ids[6];
    int aux_opponent_hand_ids[24];
    int aux_opponent_deck_ids[60];
    int aux_opponent_prize_ids[6];
    signed char action_mask[66];
};
