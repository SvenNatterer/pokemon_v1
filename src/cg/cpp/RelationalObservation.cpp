// SPDX-FileCopyrightText: © Pokémon/Nintendo/Creatures/GAME FREAK TM, ®, and character names are trademarks of Nintendo.
// SPDX-License-Identifier: LicenseRef-PTCG-ABC-Competition-Use-Only

#include "ApiData.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _MSC_VER
#  define GAME_API __declspec(dllexport)
#else
#  define GAME_API __attribute__((visibility("default")))
#endif

namespace {

constexpr int kEntitySlots = 12;
constexpr int kEntityFeatures = 36;
constexpr int kMaxOptions = 65;
constexpr int kStopAction = 65;
constexpr int kOptionFeatures = 21;
constexpr int kMaxCardId = 1999;
int BoundedId(int card_id) {
    return card_id > 0 && card_id <= kMaxCardId ? card_id : 0;
}

int CardId(const State& state, CardRef ref, bool hide_reverse = false) {
    if (ref.isNull()) return 0;
    const Card& card = state.getCard(ref);
    if (hide_reverse && card.reverse) return 0;
    return BoundedId(card.cardId);
}

int EnergyIndex(EnergyType energy) {
    return EnergyTypeIndex(energy);
}

int WeaknessIndex(EnergyType energy) {
    // The Python reference maps JSON null through _energy_value(None) to 0.
    return energy == EnergyType::Colorless ? 0 : EnergyIndex(energy);
}

int StaticPokemonType(const CardMaster& card) {
    EnergyType energy = card.energyType;
    if (energy == (EnergyType::Psychic | EnergyType::Darkness)) {
        energy = EnergyType::Colorless;
    }
    return EnergyIndex(energy);
}

std::vector<EnergyType> PokemonEnergies(State& state, int player, CardRef pokemon) {
    std::vector<EnergyType> result;
    state.getEnergies(player, pokemon, result);
    return result;
}

template <typename Cost>
int AttackDeficit(const std::vector<EnergyType>& attached, const Cost& cost) {
    int attached_counts[12] = {};
    for (EnergyType energy : attached) {
        const int index = EnergyIndex(energy);
        if (index >= 0 && index < 12) attached_counts[index]++;
    }

    int missing_specific = 0;
    int colorless_cost = 0;
    for (EnergyType required : cost) {
        const int index = EnergyIndex(required);
        if (index == 0) {
            colorless_cost++;
        } else if (index >= 0 && index < 12 && attached_counts[index] > 0) {
            attached_counts[index]--;
        } else {
            missing_specific++;
        }
    }

    int remaining = 0;
    for (int count : attached_counts) remaining += count;
    return missing_specific + std::max(0, colorless_cost - remaining);
}

struct OptionFields {
    int area = 0;
    int index = 0;
    int player = -1;
    int in_play_area = 0;
    int in_play_index = 0;
    int attack_id = 0;
    int card_id = 0;
    int special_condition = 0;
    int number = 0;
    int count = 0;
    bool has_player = false;
    bool has_number = false;
    bool has_count = false;
    bool has_energy_index = false;
    bool has_tool_index = false;
    int attached_index = 0;
};

OptionFields DecodeOption(const SelectOption& option) {
    OptionFields fields;
    switch (option.type) {
    case SelectOptionType::Number:
        fields.number = option.param0;
        fields.has_number = true;
        break;
    case SelectOptionType::Card:
        fields.area = option.param0;
        fields.index = option.param1;
        fields.player = option.param2;
        fields.has_player = true;
        break;
    case SelectOptionType::ToolCard:
        fields.area = option.param0;
        fields.index = option.param1;
        fields.player = option.param2;
        fields.has_player = true;
        fields.attached_index = option.param3;
        fields.has_tool_index = true;
        break;
    case SelectOptionType::EnergyCard:
        fields.area = option.param0;
        fields.index = option.param1;
        fields.player = option.param2;
        fields.has_player = true;
        fields.attached_index = option.param3;
        fields.has_energy_index = true;
        break;
    case SelectOptionType::Energy:
        fields.area = option.param0;
        fields.index = option.param1;
        fields.player = option.param2;
        fields.has_player = true;
        fields.attached_index = option.param3;
        fields.has_energy_index = true;
        fields.count = option.param4;
        fields.has_count = true;
        break;
    case SelectOptionType::Play:
        fields.index = option.param0;
        break;
    case SelectOptionType::Attach:
    case SelectOptionType::Evolve:
        fields.area = option.param0;
        fields.index = option.param1;
        fields.in_play_area = option.param2;
        fields.in_play_index = option.param3;
        break;
    case SelectOptionType::Ability:
    case SelectOptionType::Discard:
        fields.area = option.param0;
        fields.index = option.param1;
        break;
    case SelectOptionType::Attack:
        fields.attack_id = option.param0;
        break;
    case SelectOptionType::Skill:
        fields.card_id = option.param0;
        break;
    case SelectOptionType::SpecialCondition:
        fields.special_condition = option.param0;
        break;
    default:
        break;
    }
    return fields;
}

CardRef AreaCard(const State& state, int area_value, int index, int player, int perspective) {
    const AreaType area = (AreaType)area_value;
    if (player != 0 && player != 1) player = perspective;
    if (index < 0) return {};

    const PlayerState& ps = state.players[player];
    switch (area) {
    case AreaType::Deck:
        if (state.selectDeck && player == state.selectPlayer && index < ps.deck.size()) return ps.deck[index];
        break;
    case AreaType::Hand:
        if (player == perspective && index < ps.hand.size()) return ps.hand[index];
        break;
    case AreaType::Trash:
        if (index < ps.trash.size()) return ps.trash[index];
        break;
    case AreaType::Active:
        if (index < ps.active.size() && !state.getCard(ps.active[index]).reverse) return ps.active[index];
        break;
    case AreaType::Bench:
        if (index < ps.bench.size() && !state.getCard(ps.bench[index]).reverse) return ps.bench[index];
        break;
    case AreaType::Prize:
        if (index < ps.prize.size() && !state.getCard(ps.prize[index]).reverse) return ps.prize[index];
        break;
    case AreaType::Stadium:
        if (index < state.stadium.size()) return state.stadium[index];
        break;
    case AreaType::Looking:
        if ((state.lookingPlayer == perspective || state.lookingPlayer == 2) && index < state.looking.size()) {
            return state.looking[index];
        }
        break;
    default:
        break;
    }
    return {};
}

CardRef ResolveOptionCard(const State& state, const SelectOption& option, int perspective) {
    const OptionFields fields = DecodeOption(option);
    if (fields.card_id > 0) return {};

    int area = fields.area;
    int index = fields.index;
    int player = fields.has_player ? fields.player : perspective;
    if (option.type == SelectOptionType::Play && area == 0) {
        area = (int)AreaType::Hand;
    }

    CardRef referenced = AreaCard(state, area, index, player, perspective);
    if (!referenced.isNull() && (area == (int)AreaType::Active || area == (int)AreaType::Bench)) {
        if (fields.has_energy_index) {
            std::vector<CardRef> energy_cards;
            state.getEnergyCards(referenced, energy_cards);
            if (fields.attached_index >= 0 && fields.attached_index < (int)energy_cards.size()) {
                return energy_cards[fields.attached_index];
            }
        }
        if (fields.has_tool_index) {
            const auto tools = state.getAttachedToolRef(state.getCard(referenced));
            if (fields.attached_index >= 0 && fields.attached_index < tools.size()) {
                return tools[fields.attached_index];
            }
        }
    }
    if (!referenced.isNull()) return referenced;

    if (option.type == SelectOptionType::Attack || option.type == SelectOptionType::Retreat) {
        const PlayerState& player_state = state.players[perspective];
        if (!player_state.active.empty() && !state.getCard(player_state.active[0]).reverse) {
            return player_state.active[0];
        }
    }
    return {};
}

int ResolvedOptionCardId(const State& state, const SelectOption& option, int perspective) {
    const OptionFields fields = DecodeOption(option);
    if (fields.card_id > 0) return BoundedId(fields.card_id);
    return CardId(state, ResolveOptionCard(state, option, perspective));
}

struct LogView {
    int type = 0;
    int player = 0;
    int value = 0;
    int head = 0;
    int reason = 0;
    int card_id = 0;
    int card_id_target = 0;
    int from_area = 0;
    int to_area = 0;
};

LogView DecodeLog(const Log& log, int perspective) {
    LogView view;
    view.type = (int)log.logType;
    view.player = perspective;
    if (log.logType != LogType::Result && !log.param.empty()) view.player = log.param[0];

    switch (log.logType) {
    case LogType::Draw:
        if (log.param[0] == perspective) view.card_id = log.param[1];
        else view.type = (int)LogType::DrawReverse;
        break;
    case LogType::MoveCard: {
        const bool visible = log.param[5] == 0
            || (log.param[5] == 1 && log.param[0] == perspective)
            || (log.param[5] == 3 && perspective == 0)
            || (log.param[5] == 4 && perspective == 1);
        if (visible) view.card_id = log.param[1];
        else view.type = (int)LogType::MoveCardReverse;
        view.from_area = log.param[3];
        view.to_area = log.param[4];
        break;
    }
    case LogType::MoveCardReverse:
        view.from_area = log.param[1];
        view.to_area = log.param[2];
        break;
    case LogType::Play:
    case LogType::Attack:
        view.card_id = log.param[1];
        break;
    case LogType::Attach:
    case LogType::Evolve:
    case LogType::Devolve:
        view.card_id = log.param[1];
        view.card_id_target = log.param[3];
        break;
    case LogType::MoveAttached:
        view.card_id = log.param[1];
        break;
    case LogType::HpChange:
        view.card_id = log.param[1];
        view.value = log.param[3];
        break;
    case LogType::Poisoned:
    case LogType::Burned:
    case LogType::Asleep:
    case LogType::Paralyzed:
    case LogType::Confused:
        view.card_id = log.param[2];
        break;
    case LogType::Coin:
        view.head = log.param[1];
        break;
    case LogType::Result:
        view.reason = log.param[1];
        break;
    default:
        break;
    }
    view.card_id = BoundedId(view.card_id);
    view.card_id_target = BoundedId(view.card_id_target);
    return view;
}

std::vector<LogView> ObservationLogs(const ApiData& data, int perspective) {
    std::vector<LogView> result;
    const State& state = data.state;
    int start = 0;
    int end = (int)state.logs.size();
    if (data.observationPlayer == perspective) {
        start = std::clamp(data.observationLogStart, 0, end);
        end = std::clamp(data.observationLogEnd, start, end);
    }
    for (int index = start; index < end; index++) {
        if (state.logs[index].logType <= LogType::Result) {
            result.push_back(DecodeLog(state.logs[index], perspective));
        }
    }
    return result;
}

void FillActionMask(const State& state, const int* pending, int pending_count, V6ObservationBuffer& out) {
    const int option_count = std::min((int)state.options.size(), kMaxOptions);
    for (int index = 0; index < option_count; index++) out.action_mask[index] = 1;
    if (pending != nullptr) {
        for (int index = 0; index < pending_count; index++) {
            if (pending[index] >= 0 && pending[index] < option_count) out.action_mask[pending[index]] = 0;
        }
    }
    const int min_count = std::min(option_count, std::max(0, state.selectMin));
    const int max_count = std::min(option_count, std::max(0, state.selectMax));
    if (pending_count >= min_count && (min_count == 0 || max_count > 1)) out.action_mask[kStopAction] = 1;
}

void FillAuxTarget(ApiData& data, int perspective, V6ObservationBuffer& out) {
    const int hidden_player = 1 - perspective;
    int counts[2000] = {};
    for (int card_id : data.game.config.decks[hidden_player].cards) {
        card_id = BoundedId(card_id);
        if (card_id > 0) counts[card_id]++;
    }

    State& state = data.state;
    const PlayerState& hidden = state.players[hidden_player];
    auto subtract = [&](int card_id) {
        card_id = BoundedId(card_id);
        if (card_id > 0 && counts[card_id] > 0) counts[card_id]--;
    };
    auto subtract_pokemon = [&](CardRef ref) {
        if (ref.isNull() || state.getCard(ref).reverse) return;
        subtract(CardId(state, ref));
        for (EnergyType energy : PokemonEnergies(state, hidden_player, ref)) subtract(EnergyIndex(energy));
    };
    if (!hidden.active.empty()) subtract_pokemon(hidden.active[0]);
    for (CardRef ref : hidden.bench) subtract_pokemon(ref);
    for (CardRef ref : hidden.trash) subtract(CardId(state, ref));

    const double denominator = std::log1p(60.0);
    for (int card_id = 1; card_id < 2000; card_id++) {
        if (counts[card_id] > 0) out.aux_target[card_id] = (float)(std::log1p((double)counts[card_id]) / denominator);
    }
}

void FillPrivilegedAuxTargets(ApiData& data, int perspective, V6ObservationBuffer& out) {
    State& state = data.state;
    const PlayerState& us = state.players[perspective];
    const PlayerState& them = state.players[1 - perspective];

    // FixedList::pop() draws from the end of PlayerState::deck. Export in draw
    // order so target index zero is the next card drawn. CardId intentionally
    // does not hide reverse cards because these are targets, not actor inputs.
    for (int index = 0; index < 60 && index < us.deck.size(); index++) {
        out.aux_own_deck_ids[index] = CardId(
            state, us.deck[us.deck.size() - 1 - index]
        );
    }
    for (int index = 0; index < 6 && index < us.prize.size(); index++) {
        out.aux_own_prize_ids[index] = CardId(state, us.prize[index]);
    }
    for (int index = 0; index < 24 && index < them.hand.size(); index++) {
        out.aux_opponent_hand_ids[index] = CardId(state, them.hand[index]);
    }
    for (int index = 0; index < 60 && index < them.deck.size(); index++) {
        out.aux_opponent_deck_ids[index] = CardId(
            state, them.deck[them.deck.size() - 1 - index]
        );
    }
    for (int index = 0; index < 6 && index < them.prize.size(); index++) {
        out.aux_opponent_prize_ids[index] = CardId(state, them.prize[index]);
    }
}

void FillEntities(ApiData& data, int perspective, V6ObservationBuffer& out) {
    State& state = data.state;
    bool retreat_available = false;
    for (const SelectOption& option : state.options) {
        if (option.type == SelectOptionType::Retreat) retreat_available = true;
    }

    for (int relative_player = 0; relative_player < 2; relative_player++) {
        const int player_index = relative_player == 0 ? perspective : 1 - perspective;
        const PlayerState& player = state.players[player_index];
        CardRef pokemon[6] = {};
        if (!player.active.empty()) pokemon[0] = player.active[0];
        for (int index = 0; index < 5 && index < player.bench.size(); index++) pokemon[index + 1] = player.bench[index];

        for (int position = 0; position < 6; position++) {
            const int slot = relative_player * 6 + position;
            const CardRef ref = pokemon[position];
            if (ref.isNull()) continue;
            const Card& card = state.getCard(ref);
            if (card.reverse) continue;
            const CardMaster& master = card.getMaster();
            out.entity_ids[slot] = BoundedId(card.cardId);
            float* features = &out.entity_features[slot * kEntityFeatures];
            features[0] = 1.0f;
            features[1] = (float)relative_player;
            features[2] = position == 0 ? 1.0f : 0.0f;
            features[3] = (float)std::max(0, position - 1) / 4.0f;
            const float hp = (float)state.getHp(card);
            const float max_hp = (float)state.getMaxHp(card);
            features[4] = hp / 400.0f;
            features[5] = max_hp / 400.0f;
            features[6] = std::max(0.0f, max_hp - hp) / 400.0f;
            features[7] = card.appear ? 1.0f : 0.0f;

            const std::vector<EnergyType> energies = PokemonEnergies(state, player_index, ref);
            for (EnergyType energy : energies) {
                const int energy_index = EnergyIndex(energy);
                if (energy_index >= 0 && energy_index < 12) {
                    features[8 + energy_index] = std::min(10.0f, features[8 + energy_index] + 0.25f);
                }
            }
            features[20] = std::min(10.0f, (float)energies.size() / 8.0f);

            const auto tools = state.getAttachedToolRef(card);
            const auto pre_evolutions = state.getPreEvolutions(card);
            std::vector<CardRef> energy_cards;
            state.getEnergyCards(ref, energy_cards);
            features[21] = tools.empty() ? 0.0f : 1.0f;
            features[22] = std::min(1.0f, (float)pre_evolutions.size() / 3.0f);
            if (!tools.empty()) out.entity_tool_ids[slot] = CardId(state, tools[0]);
            for (int index = 0; index < 3 && index < pre_evolutions.size(); index++) {
                out.entity_pre_evolution_ids[slot * 3 + index] = CardId(state, pre_evolutions[index]);
            }
            for (int index = 0; index < 8 && index < (int)energy_cards.size(); index++) {
                out.entity_energy_card_ids[slot * 8 + index] = CardId(state, energy_cards[index]);
            }

            const int retreat_cost = master.retreatCost;
            features[23] = (float)retreat_cost / 5.0f;
            features[24] = (float)std::max(0, retreat_cost - (int)energies.size()) / 5.0f;
            for (int attack_index = 0; attack_index < 2 && attack_index < (int)master.attacks.size(); attack_index++) {
                const int deficit = AttackDeficit(energies, master.attacks[attack_index]->energies);
                features[25 + attack_index] = (float)deficit / 5.0f;
                features[27 + attack_index] = deficit == 0 ? 1.0f : 0.0f;
            }
            if (position == 0) {
                features[29] = player.isPoisoned() ? 1.0f : 0.0f;
                features[30] = player.burned ? 1.0f : 0.0f;
                features[31] = player.badStatus == BadStatusType::Asleep ? 1.0f : 0.0f;
                features[32] = player.badStatus == BadStatusType::Paralyzed ? 1.0f : 0.0f;
                features[33] = player.badStatus == BadStatusType::Confused ? 1.0f : 0.0f;
                features[34] = relative_player == 0 && retreat_available ? 1.0f : 0.0f;
            }
            features[35] = std::min(1.0f, (float)master.attacks.size() / 2.0f);
        }
    }
}

void FillCardArrays(ApiData& data, int perspective, const std::vector<LogView>& logs, V6ObservationBuffer& out) {
    State& state = data.state;
    const PlayerState& us = state.players[perspective];
    const PlayerState& them = state.players[1 - perspective];
    for (int index = 0; index < 24 && index < us.hand.size(); index++) out.hand_ids[index] = CardId(state, us.hand[index]);

    const PlayerState* players[2] = {&us, &them};
    for (int relative = 0; relative < 2; relative++) {
        const CardList& discard = players[relative]->trash;
        const int start = std::max(0, discard.size() - 30);
        for (int index = start; index < discard.size(); index++) {
            out.discard_ids[relative * 30 + index - start] = CardId(state, discard[index]);
        }
        for (int index = 0; index < 6 && index < players[relative]->prize.size(); index++) {
            out.prize_ids[relative * 6 + index] = CardId(state, players[relative]->prize[index], true);
        }
    }

    int revealed_index = 0;
    if (state.selectDeck) {
        const CardList& deck = state.players[state.selectPlayer].deck;
        for (int index = 0; index < 60 && index < deck.size(); index++) {
            const int card_id = CardId(state, deck[index]);
            out.search_ids[index] = card_id;
            if (revealed_index < 120) out.revealed_ids[revealed_index++] = card_id;
        }
    }
    const bool looking_visible = state.lookingPlayer == perspective || state.lookingPlayer == 2;
    if (looking_visible) {
        for (int index = 0; index < 60 && index < state.looking.size(); index++) {
            const int card_id = CardId(state, state.looking[index]);
            out.looking_ids[index] = card_id;
            if (revealed_index < 120) out.revealed_ids[revealed_index++] = card_id;
        }
    }
    for (int index = 0; index < 60; index++) {
        out.own_deck_ids[index] = BoundedId(data.game.config.decks[perspective].cards[index]);
    }

    out.context_card_ids[0] = CardId(state, state.contextCard);
    if (state.onEffect()) out.context_card_ids[1] = CardId(state, state.getEffectCard().card);
    if (!state.stadium.empty()) out.context_card_ids[2] = CardId(state, state.stadium[0]);

    const int log_count = std::min(5, (int)logs.size());
    for (int index = 0; index < log_count; index++) {
        const LogView& log = logs[logs.size() - 1 - index];
        out.log_card_ids[index * 2] = log.card_id;
        out.log_card_ids[index * 2 + 1] = log.card_id_target;
    }
}

void FillOptions(ApiData& data, int perspective, const int* pending, int pending_count, V6ObservationBuffer& out) {
    State& state = data.state;
    const PlayerState& us = state.players[perspective];
    const PlayerState& opponent = state.players[1 - perspective];
    const int option_count = std::min((int)state.options.size(), kMaxOptions);

    for (int index = 0; index < option_count; index++) {
        const SelectOption& option = state.options[index];
        const OptionFields fields = DecodeOption(option);
        const int option_type = (int)option.type;
        const int card_id = ResolvedOptionCardId(state, option, perspective);
        const int attack_id = BoundedId(fields.attack_id);
        out.option_types[index] = option_type + 1;
        out.option_areas[index] = fields.area;
        out.option_card_ids[index] = card_id;
        out.option_attack_ids[index] = attack_id;

        float* features = &out.option_features[index * kOptionFeatures];
        const int raw_player = fields.has_player ? fields.player : perspective;
        features[0] = (float)std::abs(raw_player - perspective);
        features[1] = (float)fields.index / 60.0f;
        features[2] = (float)fields.in_play_index / 5.0f;
        features[3] = (float)(fields.has_number ? fields.number : 0) / 60.0f;
        features[4] = (float)(fields.has_count ? fields.count : 0) / 60.0f;
        if (pending != nullptr) {
            for (int selected = 0; selected < pending_count; selected++) {
                if (pending[selected] == index) features[5] = 1.0f;
            }
        }
        features[6] = card_id > 0 ? 1.0f : 0.0f;
        features[7] = attack_id > 0 ? 1.0f : 0.0f;

        int same_type_count = 0;
        int same_card_count = 0;
        for (int candidate = 0; candidate < option_count; candidate++) {
            if (state.options[candidate].type == option.type) same_type_count++;
            if (card_id > 0 && ResolvedOptionCardId(state, state.options[candidate], perspective) == card_id) same_card_count++;
        }
        features[18] = std::min(1.0f, (float)option_count / (float)kMaxOptions);
        features[19] = std::min(1.0f, (float)same_type_count / (float)kMaxOptions);
        features[20] = std::min(1.0f, (float)same_card_count / 4.0f);

        if (attack_id > 0 && AttackTable.contains(attack_id) && !opponent.active.empty()) {
            const Card& target = state.getCard(opponent.active[0]);
            if (!target.reverse) {
                const Attack& attack = AttackTable.at(attack_id);
                const int printed_damage = std::max(0, attack.damage);
                const int target_hp = std::max(0, state.getHp(target));
                int adjusted_damage = printed_damage;
                int attacker_type = -1;
                if (!us.active.empty() && !state.getCard(us.active[0]).reverse) {
                    attacker_type = StaticPokemonType(state.getCard(us.active[0]).getMaster());
                }
                const CardMaster& target_master = target.getMaster();
                if (printed_damage && attacker_type == WeaknessIndex(target_master.weakness)) adjusted_damage *= 2;
                if (printed_damage && attacker_type == WeaknessIndex(target_master.resistance)) adjusted_damage = std::max(0, adjusted_damage - 30);
                const bool is_ex = target_master.pokemonType == PokemonType::Ex;
                const bool is_mega_ex = target_master.pokemonType == PokemonType::MegaEx;
                const bool knockout = adjusted_damage > 0 && adjusted_damage >= target_hp;
                const int prizes = is_mega_ex ? 3 : (is_ex ? 2 : 1);
                
                const int our_prizes_remaining = us.prize.size();
                const float wins_game = (knockout && our_prizes_remaining <= prizes) ? 1.0f : 0.0f;
                const float remaining_prizes_after_ko = std::max(0.0f, (float)(our_prizes_remaining - (knockout ? prizes : 0)) / 6.0f);
                
                const bool opp_active_is_ex = is_ex || is_mega_ex;
                const int opp_prizes_per_ko = opp_active_is_ex ? 2 : 1;
                const float prize_trade_delta = ((knockout ? prizes : 0) - opp_prizes_per_ko) / 3.0f;
                const float prize_trade_efficiency = (float)(knockout ? prizes : 0) / (float)std::max(1, opp_prizes_per_ko);

                features[8] = std::min(1.0f, (float)printed_damage / 400.0f);
                features[9] = std::min(1.0f, (float)adjusted_damage / 400.0f);
                features[10] = std::min(1.0f, (float)target_hp / 400.0f);
                features[11] = knockout ? 1.0f : 0.0f;
                features[12] = knockout ? (float)prizes / 3.0f : 0.0f;
                features[13] = is_ex ? 1.0f : 0.0f;
                features[14] = wins_game;
                features[15] = remaining_prizes_after_ko;
                features[16] = prize_trade_delta;
                features[17] = std::min(1.0f, prize_trade_efficiency / 3.0f);
            }
        }
    }
}

void FillLegacyVector(ApiData& data, int perspective, const int* pending, int pending_count,
                      const std::vector<LogView>& logs, V6ObservationBuffer& out) {
    State& state = data.state;
    float* vector = out.vector;
    vector[0] = (float)state.turn;
    vector[1] = (float)std::abs(state.selectPlayer - perspective);
    vector[2] = state.firstPlayer != perspective ? 1.0f : 0.0f;
    vector[3] = state.supporterPlayed ? 1.0f : 0.0f;
    vector[4] = state.stadiumPlayed ? 1.0f : 0.0f;
    vector[5] = state.energyPlayed ? 1.0f : 0.0f;
    vector[6] = state.retreated ? 1.0f : 0.0f;

    int offset = 7;
    const int player_indices[2] = {perspective, 1 - perspective};
    for (int relative = 0; relative < 2; relative++) {
        const int player_index = player_indices[relative];
        const PlayerState& player = state.players[player_index];
        vector[offset] = (float)player.deck.size();
        vector[offset + 1] = (float)player.hand.size();
        vector[offset + 2] = (float)state.benchCapacity(player_index);
        vector[offset + 3] = (float)player.prize.size();
        vector[offset + 4] = (float)player.trash.size();
        vector[offset + 5] = player.isPoisoned() ? 1.0f : 0.0f;
        vector[offset + 6] = player.burned ? 1.0f : 0.0f;
        vector[offset + 7] = player.badStatus == BadStatusType::Asleep ? 1.0f : 0.0f;
        vector[offset + 8] = player.badStatus == BadStatusType::Paralyzed ? 1.0f : 0.0f;
        vector[offset + 9] = player.badStatus == BadStatusType::Confused ? 1.0f : 0.0f;
        offset += 10;

        auto fill_pokemon = [&](CardRef ref, int base) {
            if (ref.isNull() || state.getCard(ref).reverse) return;
            const Card& card = state.getCard(ref);
            vector[base] = (float)state.getHp(card);
            vector[base + 1] = (float)state.getMaxHp(card);
            vector[base + 2] = card.appear ? 1.0f : 0.0f;
            for (EnergyType energy : PokemonEnergies(state, player_index, ref)) {
                const int energy_index = EnergyIndex(energy);
                if (energy_index >= 0 && energy_index < 12) vector[base + 3 + energy_index] += 1.0f;
            }
        };
        if (!player.active.empty()) fill_pokemon(player.active[0], offset);
        offset += 15;
        for (int index = 0; index < 5; index++) {
            if (index < player.bench.size()) fill_pokemon(player.bench[index], offset);
            offset += 15;
        }
    }

    const int log_count = std::min(5, (int)logs.size());
    for (int index = 0; index < log_count; index++) {
        const LogView& log = logs[logs.size() - 1 - index];
        vector[256 + index * 4] = (float)std::abs(log.player - perspective);
        vector[257 + index * 4] = (float)log.value;
        vector[258 + index * 4] = (float)log.head;
        vector[259 + index * 4] = (float)log.reason;
        vector[639 + index * 2] = (float)log.card_id;
        vector[640 + index * 2] = (float)log.card_id_target;
        vector[1300 + index * 3] = (float)log.type;
        vector[1301 + index * 3] = (float)log.from_area;
        vector[1302 + index * 3] = (float)log.to_area;
    }

    vector[255] = (float)state.turnActionCount;
    vector[250] = (float)std::max(0, (int)state.selectContext - 1);
    vector[251] = (float)state.selectMin;
    vector[252] = (float)state.selectMax;
    vector[253] = (float)state.remainDamageCounter;
    vector[254] = (float)state.remainEnergyCost;
    vector[409] = (float)CardId(state, state.contextCard);
    if (state.onEffect()) vector[410] = (float)CardId(state, state.getEffectCard().card);
    if (!state.stadium.empty()) vector[330] = (float)CardId(state, state.stadium[0]);

    const PlayerState& us = state.players[perspective];
    const PlayerState& them = state.players[1 - perspective];
    auto fill_field = [&](const PlayerState& player, int active_base, int bench_base, int active_tool, int bench_tool) {
        if (!player.active.empty() && !state.getCard(player.active[0]).reverse) {
            vector[active_base] = (float)CardId(state, player.active[0]);
            const auto tools = state.getAttachedToolRef(state.getCard(player.active[0]));
            if (!tools.empty()) vector[active_tool] = (float)CardId(state, tools[0]);
        }
        for (int index = 0; index < 5 && index < player.bench.size(); index++) {
            if (state.getCard(player.bench[index]).reverse) continue;
            vector[bench_base + index] = (float)CardId(state, player.bench[index]);
            const auto tools = state.getAttachedToolRef(state.getCard(player.bench[index]));
            if (!tools.empty()) vector[bench_tool + index] = (float)CardId(state, tools[0]);
        }
    };
    fill_field(us, 300, 301, 331, 332);
    fill_field(them, 343, 344, 337, 338);
    for (int index = 0; index < 24 && index < us.hand.size(); index++) vector[306 + index] = (float)CardId(state, us.hand[index]);

    auto fill_discard = [&](const CardList& discard, int base) {
        const int start = std::max(0, discard.size() - 30);
        for (int index = start; index < discard.size(); index++) vector[base + index - start] = (float)CardId(state, discard[index]);
    };
    fill_discard(us.trash, 349);
    fill_discard(them.trash, 379);
    if (state.selectDeck) {
        const CardList& deck = state.players[state.selectPlayer].deck;
        for (int index = 0; index < 60 && index < deck.size(); index++) vector[411 + index] = (float)CardId(state, deck[index]);
    }
    if (state.lookingPlayer == perspective || state.lookingPlayer == 2) {
        for (int index = 0; index < 60 && index < state.looking.size(); index++) vector[471 + index] = (float)CardId(state, state.looking[index]);
    }
    for (int index = 0; index < 6 && index < us.prize.size(); index++) vector[531 + index] = (float)CardId(state, us.prize[index], true);
    for (int index = 0; index < 6 && index < them.prize.size(); index++) vector[537 + index] = (float)CardId(state, them.prize[index], true);

    auto fill_attached = [&](const PlayerState& player, int pre_base, int energy_base) {
        int pre_index = 0;
        int energy_index = 0;
        std::vector<CardRef> pokemon;
        if (!player.active.empty() && !state.getCard(player.active[0]).reverse) pokemon.push_back(player.active[0]);
        for (CardRef ref : player.bench) if (!state.getCard(ref).reverse) pokemon.push_back(ref);
        for (CardRef ref : pokemon) {
            const Card& card = state.getCard(ref);
            for (CardRef pre : state.getPreEvolutions(card)) {
                if (pre_index < 18) vector[pre_base + pre_index++] = (float)CardId(state, pre);
            }
            std::vector<CardRef> energy_cards;
            state.getEnergyCards(ref, energy_cards);
            for (CardRef energy : energy_cards) {
                if (energy_index < 30) vector[energy_base + energy_index++] = (float)CardId(state, energy);
            }
        }
    };
    fill_attached(us, 543, 579);
    fill_attached(them, 561, 609);

    vector[1490] = (float)pending_count;
    vector[1491] = (float)out.action_mask[kStopAction];
    if (pending != nullptr) {
        for (int index = 0; index < 8 && index < pending_count; index++) vector[1492 + index] = (float)(pending[index] + 1);
    }

    const int option_count = std::min((int)state.options.size(), kMaxOptions);
    for (int index = 0; index < option_count; index++) {
        const SelectOption& option = state.options[index];
        const OptionFields fields = DecodeOption(option);
        const int base = index < 50 ? 800 + index * 10 : 650 + (index - 50) * 10;
        vector[base] = (float)(int)option.type;
        vector[base + 1] = (float)BoundedId(fields.card_id);
        vector[base + 2] = (float)fields.area;
        vector[base + 3] = (float)fields.index;
        vector[base + 4] = (float)fields.in_play_area;
        vector[base + 5] = (float)fields.in_play_index;
        vector[base + 6] = (float)BoundedId(fields.attack_id);
        vector[base + 7] = (float)fields.special_condition;
        const int player = fields.has_player ? fields.player : perspective;
        vector[base + 8] = (float)std::abs(player - perspective);
        vector[base + 9] = (float)(fields.has_number ? fields.number : (fields.has_count ? fields.count : 0));
    }
}

}  // namespace

extern "C" GAME_API int GetV6Observation(ApiData* data, int perspective, const int* pending_selection,
                                          int pending_count, V6ObservationBuffer* out_buf) {
    if (out_buf != nullptr) std::memset(out_buf, 0, sizeof(*out_buf));
    if (data == nullptr || out_buf == nullptr || perspective < 0 || perspective > 1) return 30;
    try {
        pending_count = std::max(0, pending_count);
        const std::vector<LogView> logs = ObservationLogs(*data, perspective);
        FillActionMask(data->state, pending_selection, pending_count, *out_buf);
        FillAuxTarget(*data, perspective, *out_buf);
        FillPrivilegedAuxTargets(*data, perspective, *out_buf);
        FillEntities(*data, perspective, *out_buf);
        FillCardArrays(*data, perspective, logs, *out_buf);
        FillOptions(*data, perspective, pending_selection, pending_count, *out_buf);
        FillLegacyVector(*data, perspective, pending_selection, pending_count, logs, *out_buf);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[ptcg] GetV6Observation failed: %s\n", error.what());
    } catch (...) {
        std::fprintf(stderr, "[ptcg] GetV6Observation failed: unknown C++ exception\n");
    }
    std::memset(out_buf, 0, sizeof(*out_buf));
    return 99;
}
