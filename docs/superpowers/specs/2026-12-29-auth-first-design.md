# Authentication-First Rollout Design

## Goal

Introduce Supabase email/password authentication and verified account identity without exposing existing patient data APIs before ownership authorization exists. Once this milestone passes its tests, continue the rollout with clinician-patient approvals and end-to-end patient ownership enforcement.

## Existing context

- FastAPI application lives under `backend/app`; business routes use `/api/v1` and the `{code, message, data}` envelope for JSON responses.
- Supabase Python SDK and a service-role client already exist. That key bypasses RLS and stays server-only.
- Existing calibrations, therapy sessions, and attempts have no patient owner. Existing session/attempt repositories query through the service-role client.
- Migrations are SQL files under `backend/app/db/supabase/migrations/`; they are hand-maintained and must not be applied to a live project as part of this work.
- `/health` remains public. Phrase catalogue, reference audio, and transient preview remain shared/public. Account and persistent patient-data operations must not remain anonymously available during rollout.

## Rollout stages

### Stage 1 — account authentication, data routes fail closed

Add account signup, login, refresh, logout, and current-user endpoints under `/api/v1/auth`. Signup accepts only `patient` or `clinician`, validates email/password, creates a Supabase Auth identity, then creates one `user_profiles` row keyed by the Auth UUID. If profile creation fails, compensate by deleting the newly created Auth user so no unusable partial account remains.

Login and refresh return the Supabase access/refresh credentials and the server-resolved profile. The client stores tokens using platform secure storage and sends the access token in `Authorization: Bearer`. Logout attempts server-side refresh-session revocation and the client must discard both tokens regardless of the server response. Document expiry/refresh behavior from the Auth response; do not invent a fixed expiry.

The backend verifies bearer tokens through Supabase Auth’s supported user lookup, not by decoding an unverified JWT or trusting client-supplied claims. Resolve role from `user_profiles` on each authenticated request. Invalid or absent credentials return 401; authenticated role/action mismatch returns 403. Auth failures avoid disclosing whether arbitrary email addresses exist. Passwords, tokens, and authorization headers are never logged.

Add Supabase project URL, anon/public key, and environment name to backend configuration. Use the anon key for public Auth operations; use service-role credentials only for server-side profile/admin operations. No Supabase credentials are sent to clients. The profile migration constrains roles to `patient | clinician`, references `auth.users`, and stores creation/update timestamps. Add RLS and least-privilege grants as defense in depth, while explicitly treating FastAPI authorization as authoritative for service-role queries.

During this stage, return a safe structured 503 (`AUTHORIZATION_NOT_READY`) for persistent patient-data APIs: dynamic phrase creation, calibration create/read, sessions, attempts, and override. Do not merely add optional auth to these routes. Keep health and explicitly shared read/preview endpoints public. This temporary 503 is intentional; never fall back to anonymous access, including in local/test environments.

Add an idempotent development seed command for the documented patient and clinician demo emails. It takes a disposable password from a local environment variable, refuses production environments, uses Supabase Auth administration, and creates/refreshes matching profiles. Do not commit passwords or service credentials.

### Stage 2 — complete relationship and ownership rollout

After Stage 1 tests pass, continue without reopening the scope decision:

- Add clinician-patient request/relationship schema with role-pair validation, duplicate pending/active protections, and patient-only approve/reject/revoke operations.
- Add `patient_id` ownership to calibrations and therapy sessions; derive attempt ownership through the owning session.
- Enforce patient ownership and approved clinician relationships in repository/service boundaries for every patient-data read and write, including nested attempt lookup and override.
- Replace the temporary 503 guards only as each route has complete authorization. No service-role/RLS assumption substitutes for API checks.
- Add isolated tests for pending, approval, rejection, revocation, unrelated patients, and IDOR attempts; retain public-route tests for health and shared phrase routes.
- Update `docs/backend-context.md`, README, and API examples with auth, secure client token handling, access rules, demo setup, and the final route policy.

## API contracts and error behavior

- `POST /api/v1/auth/signup`: email, password, role; returns profile and tokens when Supabase returns a session. If email confirmation is enabled and no session is returned, return an account-created response without fabricating credentials; client must use login after confirmation.
- `POST /api/v1/auth/login`: email/password; returns access token, refresh token, token expiry metadata, and profile.
- `POST /api/v1/auth/refresh`: refresh token; returns rotated credentials and profile.
- `POST /api/v1/auth/logout`: authenticated session revocation where supported; client always clears local tokens.
- `GET /api/v1/auth/me`: authenticated ID, email, role, and basic profile.
- Auth JSON responses use the standard envelope. Use safe semantic errors and status codes; do not echo Supabase raw errors or credentials.

Signup requires a reasonable documented password minimum and valid email syntax. Duplicate/unknown email behavior must avoid account enumeration in unauthenticated responses. Request roles are validated against the fixed allowlist. Database conflicts are mapped to safe errors.

## Architecture

Keep routers thin. Place Auth SDK orchestration and profile operations in an auth service/repository; define typed request/response DTOs; expose reusable `current_user` and `require_role` dependencies. Allow dependency injection/mocking for tests without requiring live Supabase. Keep the service-role client lazy, and isolate Auth operations so SDK tokens are never logged or retained in process-global state. Refresh and logout use request-scoped Auth clients/session tokens rather than mutating shared client auth state across requests.

## Testing and acceptance criteria

Stage 1 is complete when:

1. Patient and clinician signup succeeds with profile role assignment; invalid roles/passwords fail; duplicate signup fails safely; profile-write failure compensates the Auth user.
2. Login and refresh return usable credentials; `/me` returns only the server-resolved profile; logout revokes where supported.
3. Missing, malformed, expired, wrong-issuer/audience, or invalidly signed tokens cannot authenticate. Tests exercise the supported Supabase verification boundary with mocks, not a home-grown JWT verifier.
4. Client-supplied role/user IDs cannot change identity or role. Error envelopes remain consistent and secrets are absent from logs/responses.
5. Demo seeding is repeatable and refuses production.
6. Health and shared phrase reads/audio/preview remain public; all persistent patient-data routes return the temporary fail-closed response until their Stage 2 checks exist.
7. Existing tests are updated for the intended route policy, and the full backend test suite passes.

Stage 2 is complete when acceptance criteria in `docs/auth.md` for request approval, patient ownership, clinician access, revocation, and nested attempt authorization pass. At that point remove the temporary 503 behavior only from routes with verified authorization coverage.

## Assumptions and boundaries

- Supabase Auth confirmation settings may vary by project; signup must handle a successful identity creation without an immediate session.
- This prototype does not establish clinical/compliance readiness. Rate limiting, recovery, audit/retention policies, account deletion, and deployment HTTPS remain rollout concerns to address before real patient use.
- SQL migrations are authored and tested locally but not applied to any remote Supabase project by this work.
- Service-role credentials remain backend-only. Frontend continues to call FastAPI only.
