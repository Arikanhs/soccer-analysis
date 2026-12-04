#!/usr/bin/env bash
# Create the CVAT admin account once. The login goes into the repo's .env (gitignored):
# CVAT_USER / CVAT_PASSWORD, used by `saha cvat ...` and for signing in at
# http://localhost:8080. Running it again does nothing if the account exists.
set -euo pipefail

ENV_FILE="$(cd "$(dirname "$0")/../.." && pwd)/.env"
touch "$ENV_FILE"

if ! grep -q '^CVAT_USER=' "$ENV_FILE"; then
  password="$(openssl rand -hex 16)"
  {
    echo ""
    echo "# Local CVAT login (tools/cvat/create-admin.sh)"
    echo "CVAT_USER=admin"
    echo "CVAT_PASSWORD=${password}"
  } >>"$ENV_FILE"
fi

user="$(grep '^CVAT_USER=' "$ENV_FILE" | tail -1 | cut -d= -f2-)"
password="$(grep '^CVAT_PASSWORD=' "$ENV_FILE" | tail -1 | cut -d= -f2-)"

docker exec -i \
  -e DJANGO_SUPERUSER_USERNAME="$user" \
  -e DJANGO_SUPERUSER_PASSWORD="$password" \
  -e DJANGO_SUPERUSER_EMAIL="${user}@localhost" \
  cvat_server bash -c '
    cd ~ && python3 manage.py shell -c "
from django.contrib.auth import get_user_model
import sys
sys.exit(0 if get_user_model().objects.filter(username=\"$DJANGO_SUPERUSER_USERNAME\").exists() else 1)
" && echo "CVAT user $DJANGO_SUPERUSER_USERNAME already exists" \
    || (python3 manage.py createsuperuser --noinput && echo "created CVAT user $DJANGO_SUPERUSER_USERNAME")'

echo "Sign in at http://localhost:8080 as ${user}; the password is CVAT_PASSWORD in .env"
