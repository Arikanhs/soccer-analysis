// Settings the app reads from .env, fixed for tests.
process.env.AUTH_SECRET = "test-secret-0123456789abcdef";
process.env.AUTH_STUB = "1";
process.env.SAHA_IMPORT_TOKEN = "test-import-token-0123456789";
delete process.env.TEAM_NAME;
