
import os
import tempfile
import unittest

TEMP = tempfile.TemporaryDirectory()

os.environ["RAJESH_DB"] = os.path.join(
    TEMP.name, "test_rajesh.db"
)
os.environ["RAJESH_SECRET"] = (
    "test-only-secret-not-for-production"
)
os.environ["RAJESH_SETUP_TOKEN"] = (
    "test-only-setup-token"
)

import main


class AppSmokeTests(unittest.TestCase):

    def test_app_exists(self):
        self.assertIsNotNone(main.app)

    def test_version(self):
        self.assertEqual(
            main.APP_VERSION,
            "3.21.0-OCR-VISION-IMAGE-INTELLIGENCE"
        )

    def test_routes(self):
        paths = {
            route.path for route in main.app.routes
        }

        for path in [
            "/",
            "/health",
            "/api/status",
            "/api/chat",
            "/api/vision/ocr",
        ]:
            self.assertIn(path, paths)

    def test_health(self):
        result = main.health()
        self.assertTrue(result["ok"])

    def test_database(self):
        with main.db() as con:
            result = con.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name='owner'"
            ).fetchone()

            self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
