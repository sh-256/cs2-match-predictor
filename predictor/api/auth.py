"""API-key authentication: ``Authorization: Bearer <key>``.

Valid keys come from the ``API_KEYS`` environment variable rather than the
database, so they survive redeploys on hosts with an ephemeral disk and can be
rotated without a migration or an admin login.
"""

from __future__ import annotations

import hashlib
from secrets import compare_digest

from django.conf import settings
from drf_spectacular.extensions import OpenApiAuthenticationExtension
from rest_framework.authentication import BaseAuthentication, get_authorization_header
from rest_framework.exceptions import AuthenticationFailed


class ApiClient:
    """The ``request.user`` of a request that presented a valid API key."""

    is_authenticated = True

    def __init__(self, key: bytes):
        # Identifies the client to the rate limiter without exposing the key.
        self.pk = hashlib.sha256(key).hexdigest()[:16]


class ApiKeyAuthentication(BaseAuthentication):
    keyword = "Bearer"

    def authenticate(self, request):
        parts = get_authorization_header(request).split()
        if not parts or parts[0].lower() != self.keyword.lower().encode():
            return None  # no key offered: anonymous
        if len(parts) != 2:
            raise AuthenticationFailed("Expected 'Authorization: Bearer <key>'.")

        offered = parts[1]
        # Compare against every key in constant time (no early exit).
        matches = [compare_digest(offered, key.encode()) for key in settings.API_KEYS]
        if not any(matches):
            raise AuthenticationFailed("Invalid API key.")
        return ApiClient(offered), None

    def authenticate_header(self, request):
        # Sent as WWW-Authenticate; without it DRF answers 403 instead of 401.
        return self.keyword


class ApiKeyScheme(OpenApiAuthenticationExtension):
    """Adds the "Authorize" button to the generated docs."""

    target_class = ApiKeyAuthentication
    name = "ApiKey"

    def get_security_definition(self, auto_schema):
        return {"type": "http", "scheme": "bearer"}
