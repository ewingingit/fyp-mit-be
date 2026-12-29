# Backend Authentication Plan

## Purpose and scope

Add email/password authentication and role-aware access to the MIT backend while retaining the existing rule that the client communicates with the backend through FastAPI, not directly with Supabase. This is a prototype plan: accounts may be registered dynamically, and a small set of development-only demo accounts will be provided for testing.

The initial roles are fixed to:

- **Patient** — owns their therapy data and can approve or reject clinician access requests.
- **Clinician** — can view data only for patients who have explicitly approved a relationship with that clinician.

Users select one of these roles at signup. There is no admin role and no user-defined/custom role system in this scope. “Role creation” means creating an account with one of the supported roles and assigning that role to its profile.

## Existing backend context

- The API is a FastAPI application. Business endpoints are under `/api/v1` and JSON responses generally use `{code, message, data}`.
- Supabase is already used for Postgres and private Storage. The backend uses a server-only service-role key, which bypasses RLS and must never be exposed to clients.
- The API currently has no users, authentication, or ownership checks. Therapy sessions, attempts, and vocal calibrations are not associated with an account.
- `docs/backend-context.md` describes the current unauthenticated behavior; update it when authentication is implemented so it no longer claims that all routes are anonymous.

## Prototype accounts and credentials

Provide repeatable development fixtures for at least these example identities:

| Role | Example email |
|---|---|
| Patient | `patient.demo@example.test` |
| Clinician | `clinician.demo@example.test` |

Create or refresh these accounts with a development-only seed script using Supabase Auth's administrative API and the server-side service-role credential. Use a documented disposable password supplied through a local environment variable or another local-only secret input; do not commit plaintext passwords, real personal information, or production credentials. Make seeding idempotent and refuse to run when the environment is marked production. Demo accounts supplement normal signup; they do not replace it.

## Proposed API behavior

Keep the client-to-backend boundary: the frontend calls FastAPI, and FastAPI communicates with Supabase Auth and Postgres. Add the Supabase project URL and public/anon key to backend configuration as needed for Auth operations. Keep the service-role key server-only. Never log passwords, access tokens, refresh tokens, or authorization headers.

Proposed endpoints under `/api/v1`:

| Method and path | Purpose |
|---|---|
| `POST /auth/signup` | Register email/password with a required `patient` or `clinician` role; create the corresponding profile. |
| `POST /auth/login` | Authenticate email/password and return the access/refresh credentials required by the client, plus the user's profile. |
| `POST /auth/logout` | Revoke/sign out the refresh session where supported; the client also discards its local credentials. |
| `GET /auth/me` | Return the authenticated user's ID, email, role, and basic profile. |
| `POST /clinician-patient-requests` | Clinician requests access using a patient's unique account ID. Creates a pending request only; grants no data access. |
| `GET /clinician-patient-requests` | Return the authenticated user's relevant incoming/outgoing requests and their statuses. |
| `POST /clinician-patient-requests/{request_id}/approve` | The addressed patient approves a pending request, creating an active clinician-patient relationship. |
| `POST /clinician-patient-requests/{request_id}/reject` | The addressed patient rejects a pending request. |
| `DELETE /clinician-patient-relationships/{patient_id}` | Patient revokes an active relationship; clinician access ends immediately. |

Exact paths and request/response fields may be adjusted to match existing router conventions during implementation. JSON success and error bodies should follow the backend's standard `{code, message, data}` envelope. Use `401` for absent/invalid authentication, `403` for an authenticated but unauthorized action, `404` for inaccessible or missing resources, and `409` for duplicate or conflicting pending/active relationships. Avoid revealing whether an arbitrary email or patient ID belongs to an account in unauthenticated responses.

### Authentication flow

1. Signup validates the email, password policy, and role allowlist. Supabase Auth creates the credential identity; the backend creates one profile with the same Auth UUID and selected role.
2. Login verifies credentials through Supabase Auth. The client stores the returned tokens using platform-appropriate secure storage and sends `Authorization: Bearer <access_token>` on protected API calls.
3. FastAPI verifies token signature, issuer, expiry, and intended audience using Supabase's supported verification mechanism. Do not trust a decoded-but-unverified JWT or a role sent by the client. Resolve role and account status from the profile (or verified claims only if their lifecycle is explicitly kept in sync).
4. Logout invalidates the refresh session where supported and the client clears both access and refresh tokens. Document access-token expiry and refresh behavior for the client.

## Data model and ownership

Add a database migration for the following concepts:

- **User profile:** `user_id` (primary/foreign key to Supabase Auth user), `role` constrained to `patient | clinician`, and timestamps. Keep email authoritative in Supabase Auth rather than duplicating it unless a concrete query need requires a synchronized copy.
- **Clinician-patient request/relationship:** UUID, `clinician_id`, `patient_id`, status (`pending | approved | rejected | revoked` or an active relationship plus a separate request record), created/updated/responded timestamps. Enforce valid role pairings, prevent duplicate active relationships and ambiguous duplicate pending requests, and ensure only the addressed patient can approve or reject.
- **Ownership fields:** associate vocal calibrations and therapy sessions with `patient_id`; attempts inherit patient ownership through their session. Phrase catalogue/rendering data can remain shared unless implementation identifies patient-specific content. Preserve ownership when deriving child-resource access.

Use UUIDs as stable account identifiers. A clinician may request a relationship using a patient's unique ID, but knowing or submitting that ID does not itself authorize reading the patient's records. Only an approved relationship grants clinician access. Patients retain access to their own records and may revoke a clinician relationship.

Because the current backend uses a service-role Supabase client that bypasses RLS, authorization must be enforced in FastAPI service/repository boundaries for every protected read and write. Add database constraints and RLS policies as defense in depth where feasible, but do not assume RLS protects queries issued with the service-role key. Never accept `patient_id`, `clinician_id`, or role from request data as proof of access; derive the caller identity from the verified token and validate relationships on the server.

## Route protection and migration strategy

Classify existing endpoints before enforcing authentication:

- Keep liveness (`GET /health`) public.
- Protect account, relationship, session, attempt, calibration, and any patient-specific endpoints.
- Decide explicitly whether the phrase catalogue and reference audio remain public/shared or require authentication; do not accidentally make patient-owned data public while migrating routes.
- Require patients to create/read their own therapy sessions and calibrations. Permit clinicians to read only approved patients' data and perform only explicitly authorized clinician actions (including the existing attempt override, if that is intended to be clinician-only).
- Ensure an attempt lookup or override is authorized through its owning session and patient, not just by possession of an attempt UUID.

For a development transition, authentication may be feature-gated only in local/test environments. Production configuration must fail closed: protected endpoints must not silently fall back to anonymous access. Update CORS if required for the `Authorization` header; do not enable cookie credentials unless the design later adopts cookie-based sessions.

## Implementation phases

1. **Contracts and schema:** settle route policy, token lifecycle, password policy, and ownership rules; add profile and relationship migrations, indexes, constraints, and test fixtures.
2. **Auth service and account endpoints:** configure Supabase Auth safely; implement signup, login, logout, current-user lookup, profile creation, and idempotent development seed script.
3. **Authorization primitives:** add verified bearer-token dependencies and role/ownership checks with a consistent error envelope; test invalid, expired, and wrong-role credentials.
4. **Approval workflow:** implement relationship request/list/approve/reject/revoke behavior; verify approval is required before any clinician patient-data access.
5. **Protect existing data APIs:** add patient ownership to calibrations/sessions and enforce access on reads, writes, attempts, and overrides. Review every route, including nested resource lookup paths.
6. **Client/API documentation and rollout:** document token persistence/refresh, signup role selection, patient approval UX, demo setup, and update `docs/backend-context.md`, README, OpenAPI descriptions, and Postman examples.

## Test and acceptance criteria

- A patient and clinician can sign up with their chosen supported role, log in, retrieve their own profile, and receive usable token responses. Invalid roles and duplicate emails fail safely.
- Demo seeding creates or updates the documented demo identities in a development environment, is repeatable, and cannot run in production.
- Missing, malformed, expired, or invalidly signed tokens cannot access protected routes. Client-supplied role or owner IDs cannot elevate privileges.
- Clinician requests remain pending and reveal no patient records before approval. Only the target patient can approve/reject; after approval the clinician can access only that patient's allowed records. Rejection and revocation deny access immediately.
- Patients cannot read or mutate another patient's sessions, calibrations, or attempts. Clinicians cannot access unlinked patients. Authorization is checked through session/attempt ownership, including override endpoints.
- Public/shared endpoints are explicitly tested as public; all other routes fail closed. Existing non-auth tests are updated for the intended auth policy without weakening authorization checks.
- Responses preserve the API envelope and avoid leaking whether arbitrary emails/IDs exist. Passwords/tokens do not appear in logs or committed fixtures.

## Security and prototype limitations

Hardcoded demo identities are test fixtures only, not a substitute for authentication. Never hardcode plaintext passwords in source control or ship demo credentials in a production deployment. Use HTTPS outside local development, rate-limit signup/login and relationship requests, apply a password policy, and avoid account-enumeration responses. Supabase service-role credentials remain server-side and are used only for narrowly scoped administrative operations. Before real clinical or patient use, review privacy, retention, audit logging, recovery, account deletion, and applicable compliance requirements; this prototype plan alone does not establish production readiness.
