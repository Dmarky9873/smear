"""End-to-end checks at the same fair-information boundary as live play."""
import json
import random
import unittest
from collections import Counter
from unittest.mock import patch

from backend.bots.base import BotInformationAccess
from backend.bots.registry import _fingerprint_paths_for_spec, get_ready_bot_spec
from backend.bots.shmir_bot import _Position
from backend.bots.shmir_equity import MatchEquity, _FUTURES, _future
from backend.bots.shmir_sampling import encode_card
from backend.bots.shmir_v3 import ShmirV3Player, _opening_deals, _separated
from backend.gameplay import MatchController, build_bot_observation
from backend.persistence import dump_match_controller, restore_match_controller


def table(n=3, teams=None, **kw):
    with patch("backend.models.random.shuffle", random.Random(8129).shuffle):
        return MatchController.create(n, list("ABCDEFGH"[:n]), teams, **kw)


class CandidateTests(unittest.TestCase):
    def test_runtime_bundles_and_search_are_fingerprinted(self):
        spec = get_ready_bot_spec("shmir-v3")
        self.assertEqual(spec.factory("A").information_access, BotInformationAccess.FAIR_INFORMATION)
        sources, paths = _fingerprint_paths_for_spec(spec)
        self.assertEqual({p.name for p in paths}, {"shmir_v3.json", "shmir_bids.json"})
        self.assertTrue(all(p.is_file() for p in paths))
        self.assertIn("shmir_endgame.py", {p.name for p in sources})
        self.assertIn("shmir_memory.py", {p.name for p in sources})

    def test_stratification_represents_unseen_cards_and_undealt_pile(self):
        game = table()
        for seat in range(3):
            obs = build_bot_observation(game.session, "ABC"[seat])
            own = set(map(encode_card, obs.own_hand))
            batch = list(_opening_deals(obs, seat, 8))
            self.assertEqual(batch[:3], list(_opening_deals(obs, seat, 3)))
            for hands in batch:
                self.assertEqual(set(hands[seat]), own)
                self.assertEqual(len(set.union(*map(set, hands))), 18)
            for rival in set(range(3)) - {seat}:
                counts = Counter(c for hands in batch for c in hands[rival])
                self.assertEqual(len(counts), 16)
                self.assertEqual(set(counts.values()), {3})

    def test_private_redistribution_cannot_affect_a_decision(self):
        game = table()
        state = game.session.game.round_state
        player = ShmirV3Player("A")
        before = random.getstate()
        choices = []
        for _ in range(2):
            choices.append(player.choose_auction_action_from_observation(
                build_bot_observation(game.session, "A")
            ))
            hand = state.players[1].cards
            outside = state.hidden_cards
            out = min(hand, key=lambda c: c.code)
            into = min(outside, key=lambda c: c.code)
            state.players[1].receive_new_hand((hand - {out}) | {into})
            state.hidden_cards = (outside - {into}) | {out}
            self.assertNotIn(out, state.players[1].cards)
            self.assertIn(into, state.players[1].cards)
        self.assertEqual(choices[0], choices[1])
        self.assertEqual(before, random.getstate())

    def test_completed_round_persists_once_and_new_match_forgets(self):
        game = table(player_bot_ids=["shmir-v3", "greedy", "greedy"])
        game.run_bot_turns()
        self.assertEqual(game.session.phase, "round_complete")
        bot = game.session.bots["A"]
        before = bot.snapshot_memory()
        self.assertEqual(before["round"], 1)
        game.get_state()
        self.assertEqual(before, bot.snapshot_memory())
        game.next_round()
        snapshot = json.loads(json.dumps(dump_match_controller(game)))
        restored = restore_match_controller(snapshot)
        self.assertEqual(restored.session.bots["A"].snapshot_memory(), before)
        del snapshot["bot_memory"]
        self.assertEqual(restore_match_controller(snapshot).session.bots["A"].snapshot_memory()["round"], 0)
        table(bots={"A": bot})
        self.assertEqual(bot.snapshot_memory(), {"round": 0, "seats": []})

    def test_late_race_rotates_seats_and_respects_contracts(self):
        game = table(teams=[("B",), ("C",), ("A",)])
        game.session.match_scores.update(A=20, B=19, C=20)
        pos = _Position(build_bot_observation(game.session, "A"))
        equity = MatchEquity(pos, 2, 0.4)
        self.assertEqual(equity.order, (0, 1, 2))
        self.assertEqual(equity([1, 3, 2], 0, 2), 1)
        self.assertEqual(equity([1, 3, 2], 2, 3), 0)
        self.assertTrue(0 < equity([1, 3, 2], 0, 3) < 1)
        self.assertAlmostEqual(sum(row[2] for row in _FUTURES), 1)
        self.assertAlmostEqual(sum(_future((15, 20, 19), i, 2) for i in range(3)), 1)
        self.assertEqual(MatchEquity(pos, 2, 0)([1, 3, 2], 0, 3), pos.value([1, 3, 2], 0, 3))

    def test_shortcuts_for_clear_decisions_and_forced_cards(self):
        self.assertTrue(_separated([40, 4, 3], 60, 0.1))
        self.assertFalse(_separated([40, 39, 3], 60, 0.1))
        game = table()
        game.place_bid(6)
        game.pass_auction()
        game.pass_auction()
        self.assertTrue(game.session.auction.state.is_complete)
        for _ in range(15):
            game.play_card(game.get_legal_actions()[0]["card_code"])
        name = game.session.game.round_state.current_player.name
        obs = build_bot_observation(game.session, name)
        with patch("backend.bots.shmir_v3.sample_deals", side_effect=AssertionError):
            self.assertIn(ShmirV3Player(name).choose_card_from_observation(obs), obs.own_hand)

    def test_actual_match_controller_all_sizes_and_layouts(self):
        for n,teams in [(3,None),(4,[("A","B"),("C","D")]),(4,[("A","C"),("B","D")]),
                        *((n,None) for n in range(4,9))]:
            with self.subTest(n=n,teams=teams):
                game = table(n, teams, player_bot_ids=["shmir-v3"] + ["greedy"] * (n - 1))
                game.run_bot_turns()
                self.assertEqual(game.session.phase, "round_complete")
                self.assertEqual(game.session.bots["A"].snapshot_memory()["round"], 1)
