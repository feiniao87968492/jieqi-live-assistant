// Rules oracle for the Jieqi match runner.
// It links the unmodified AB-JChess position rules. It does not search or load NNUE.

#include <deque>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "bitboard.h"
#include "movegen.h"
#include "position.h"
#include "types.h"
#include "uci.h"

namespace {

using namespace Stockfish;

constexpr std::string_view PieceChars(" RACPNBK racpnbkXx");

Piece piece_from_char(char token, const char* role) {
    const std::size_t idx = PieceChars.find(token);
    if (idx == std::string_view::npos || idx == NO_PIECE || idx >= PIECE_NB)
        throw std::invalid_argument(std::string("invalid ") + role + " identity suffix");
    const Piece pc = Piece(idx);
    if (type_of(pc) < ROOK || type_of(pc) > BISHOP)
        throw std::invalid_argument(std::string("invalid ") + role + " identity suffix");
    return pc;
}

void apply_history(Position& pos, std::deque<StateInfo>& states, const std::string& token) {
    if (token.size() < 4 || token.size() > 6)
        throw std::invalid_argument("history move must contain four coordinates and valid identities");

    const Move move = UCIEngine::to_move(pos, token.substr(0, 4));
    if (move == Move::none())
        throw std::invalid_argument("illegal or malformed move in position history");

    const bool movedDark    = pos.move_dark(move);
    const bool capturedDark = pos.capture(move) && pos.is_dark(move.to_sq());
    const Color mover       = pos.side_to_move();
    const std::size_t minimum = 4 + std::size_t(movedDark);
    const std::size_t maximum = minimum + std::size_t(capturedDark);
    if (token.size() < minimum || token.size() > maximum)
        throw std::invalid_argument("identity suffix does not match the hidden move/capture");

    std::size_t suffix = 4;
    std::optional<Piece> movedIdentity;
    std::optional<Piece> capturedIdentity;
    if (movedDark)
    {
        const Piece pc = piece_from_char(token[suffix++], "moved-dark");
        if (color_of(pc) != mover)
            throw std::invalid_argument("wrong color for moved-dark identity suffix");
        if (pos.rest_piece(pc) <= 0)
            throw std::invalid_argument("moved-dark identity is absent from the pool");
        movedIdentity = pc;
    }
    if (capturedDark && suffix < token.size())
    {
        const Piece pc = piece_from_char(token[suffix++], "captured-dark");
        if (color_of(pc) != ~mover)
            throw std::invalid_argument("wrong color for captured-dark identity suffix");
        if (pos.rest_piece(pc) <= 0)
            throw std::invalid_argument("captured-dark identity is absent from the pool");
        capturedIdentity = pc;
    }

    states.emplace_back();
    pos.do_move(move, states.back());
    if (movedIdentity)
        pos.do_flip(move.to_sq(), *movedIdentity);
    if (capturedIdentity)
        pos.remove_rest_piece(*capturedIdentity);
}

std::string judge_name(Position& pos) {
    if (MoveList<LEGAL>(pos).size() == 0)
        return "stm_loss";

    Value result = VALUE_NONE;
    const bool ruled = pos.rule_judge(result, 0, CHASING_RULE_SKYRULE_JIEQI);
    if (!ruled || result == VALUE_NONE)
        return "none";
    if (result == VALUE_DRAW)
        return "draw";
    if (result > VALUE_DRAW)
        return "stm_win";
    return "stm_loss";
}

void answer(const std::string& fen, const std::vector<std::string>& moves) {
    std::deque<StateInfo> states(1);
    Position pos;
    pos.set(fen, &states.back());
    for (const std::string& token : moves)
        apply_history(pos, states, token);

    std::cout << "fen " << pos.fen() << "\n";
    std::cout << "side " << (pos.side_to_move() == WHITE ? "w" : "b") << "\n";
    std::cout << "legal";
    for (const auto& ext : MoveList<LEGAL>(pos))
        std::cout << " " << UCIEngine::move(ext);
    std::cout << "\n";
    std::cout << "judge " << judge_name(pos) << "\n";
    std::cout << "." << std::endl;
}

std::vector<std::string> split_moves(const std::string& text) {
    std::vector<std::string> moves;
    std::istringstream in(text);
    std::string token;
    while (in >> token)
        moves.push_back(token);
    return moves;
}

}  // namespace

int main() {
    Bitboards::init();
    Position::init();

    std::string line;
    while (std::getline(std::cin, line))
    {
        if (line == "quit")
            return 0;
        if (line.rfind("query ", 0) != 0)
        {
            std::cout << "error expected query" << "\n." << std::endl;
            continue;
        }
        const std::string body = line.substr(6);
        const std::size_t bar = body.find(" |");
        if (bar == std::string::npos)
        {
            std::cout << "error query requires a ' |' separator" << "\n." << std::endl;
            continue;
        }
        try
        {
            std::string fen = body.substr(0, bar);
            std::string rest = body.substr(bar + 2);
            if (!rest.empty() && rest[0] == ' ')
                rest.erase(rest.begin());
            answer(fen, split_moves(rest));
        } catch (const std::exception& error)
        {
            std::cout << "error " << error.what() << "\n." << std::endl;
        }
    }
    return 0;
}
