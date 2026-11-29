import tempfile
import unittest
from pathlib import Path

from session_store import SessionStore, hash_owner_token, serialize_inventory


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "chat.sqlite3"
        self.store = SessionStore(self.database_path)
        self.owner_a = hash_owner_token("browser-owner-token-a" * 2)
        self.owner_b = hash_owner_token("browser-owner-token-b" * 2)
        self.store.ensure_owner(self.owner_a)
        self.store.ensure_owner(self.owner_b)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_sessions_messages_and_inventory_survive_store_reopen(self):
        first = self.store.create_session(self.owner_a)
        second = self.store.create_session(self.owner_a)
        self.store.append_turn(self.owner_a, first["id"], "What can I cook?", "Try chickpea curry.")
        self.store.set_inventory(
            self.owner_a,
            first["id"],
            [{"name": "Chickpeas", "quantity": "1 can"}, {"name": "Spinach", "quantity": "2 handfuls"}],
        )

        reopened = SessionStore(self.database_path)
        self.assertEqual({row["id"] for row in reopened.list_sessions(self.owner_a)}, {first["id"], second["id"]})
        self.assertEqual(
            [message["content"] for message in reopened.get_messages(self.owner_a, first["id"])],
            ["What can I cook?", "Try chickpea curry."],
        )
        self.assertEqual(
            reopened.get_inventory(self.owner_a, first["id"]),
            [{"name": "Chickpeas", "quantity": "1 can"}, {"name": "Spinach", "quantity": "2 handfuls"}],
        )
        self.assertEqual(reopened.get_messages(self.owner_a, second["id"]), [])

    def test_owner_isolation_and_cross_owner_writes_are_denied(self):
        session = self.store.create_session(self.owner_a)
        self.assertTrue(self.store.owns_session(self.owner_a, session["id"]))
        self.assertFalse(self.store.owns_session(self.owner_b, session["id"]))
        self.assertEqual(self.store.list_sessions(self.owner_b), [])
        with self.assertRaises(LookupError):
            self.store.append_turn(self.owner_b, session["id"], "Private?", "No")
        with self.assertRaises(LookupError):
            self.store.set_inventory(self.owner_b, session["id"], [{"name": "Secret", "quantity": ""}])
        self.assertEqual(self.store.get_messages(self.owner_a, session["id"]), [])
        self.assertEqual(self.store.get_inventory(self.owner_a, session["id"]), [])

    def test_inventory_prompt_format_is_readable(self):
        self.assertEqual(serialize_inventory([]), "No saved inventory yet. Ask the user what ingredients they have when useful.")
        self.assertEqual(
            serialize_inventory([{"name": "Rice", "quantity": "2 cups"}, {"name": "Salt", "quantity": ""}]),
            "- Rice (2 cups)\n- Salt",
        )


if __name__ == "__main__":
    unittest.main()
