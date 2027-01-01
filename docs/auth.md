# Backend Authentication and Patient Access

## Purpose and scope

This document records the implemented email/password authentication and role-aware access model for the MIT backend. The client communicates with the backend through FastAPI, not directly with Supabase. Accounts may be registered dynamically, and a small set of development-only demo accounts is available for testing.

The initial roles are fixed to:

- **Patient** — owns their therapy data and can approve or reject clinician access requests.
- **Clinician** — can view data only for patients who have explicitly approved a relationship with that clinician.

Users select one of these roles at signup. There is no admin role and no user-defined/custom role system in this scope. “Role creation” means creating an account with one of the supported roles and assigning that role to its profile.

## Existing backend context

- The API is a FastAPI application. Business endpoints are under `/api/v1` and JSON responses generally use `{code, message, data}`.
- Supabase is already used for Postgres and private Storage. The backend uses a server-only service-role key, which bypasses RLS and must never be exposed to clients.
- Supabase Auth provides identity; `user_profiles` stores the API authorization role. Therapy sessions and vocal calibrations store patient ownership; attempts inherit ownership through their session.
- SQL migrations are authored under `backend/app/db/supabase/migrations/` and are not automatically applied. Validate them against disposable local Supabase before deployment.

## Prototype accounts and credentials

Provide repeatable development fixtures for at least these example identities:

| Role | Example email |
|---|---|
| Patient | `patient.demo@example.test` |
| Clinician | `clinician.demo@example.test` |

Create or refresh these accounts with a development-only seed script using Supabase Auth's administrative API and the server-side service-role credential. Use a documented disposable password supplied through a local environment variable or another local-only secret input; do not commit plaintext passwords, real personal information, or production credentials. Make seeding idempotent and refuse to run when the environment is marked production. Demo accounts supplement normal signup; they do not replace it.

## Implemented API behavior

Keep the client-to-backend boundary: the frontend calls FastAPI, and FastAPI communicates with Supabase Auth and Postgres. Add the Supabase project URL and public/anon key to backend configuration as needed for Auth operations. Keep the service-role key server-only. Never log passwords, access tokens, refresh tokens, or authorization headers.

Implemented endpoints under `/api/v1`:

| Method and path | Purpose |
|---|---|
| `POST /auth/signup` | Register email/password with a required `patient` or `clinician` role; create the corresponding profile. |
| `POST /auth/login` | Authenticate email/password and return the access/refresh credentials required by the client, plus the user's profile. |
| `POST /auth/logout` | Revoke/sign out the refresh session where supported; the client also discards its local credentials. |
| `GET /auth/me` | Return the authenticated user's ID, email, role, display name, and profile timestamps. |
| `GET /profile` | Return the authenticated user's own profile in the standard envelope. |
| `PATCH /profile` | Update the caller's `display_name` only. Role, email, and user ID are immutable. |
| `POST /clinician-patient-requests` | Clinician requests access using a patient's unique account ID. Creates a pending request only; grants no data access. |
| `GET /clinician-patient-requests` | Return the authenticated user's relevant incoming/outgoing requests and their statuses. |
| `POST /clinician-patient-requests/{request_id}/approve` | The addressed patient approves a pending request, creating an active clinician-patient relationship. |
| `POST /clinician-patient-requests/{request_id}/reject` | The addressed patient rejects a pending request. |
| `DELETE /clinician-patient-relationships/{clinician_id}` | Patient revokes an active relationship; clinician access ends immediately. |
| `GET /patients` | Clinician lists only patients with an approved active relationship. |

JSON success and error bodies follow the backend's standard `{code, message, data}` envelope. Use `401` for absent/invalid authentication, `403` for an authenticated but unauthorized action, `404` for inaccessible or missing resources, and `409` for duplicate or conflicting pending/active relationships. Avoid revealing whether an arbitrary email or patient ID belongs to an account in unauthenticated responses.

### Profile

`GET /api/v1/profile` returns the same resolved profile shape used by `/auth/me` and login/refresh:

```json
{
  "user_id": "uuid",
  "email": "patient@example.test",
  "role": "patient",
  "display_name": "Maya Chen",
  "created_at": "2026-12-29T00:00:00+00:00",
  "updated_at": "2026-12-30T00:00:00+00:00"
}
```

`PATCH /api/v1/profile` accepts exactly one field, `display_name` (`string | null`). Values are trimmed with internal whitespace collapsed, limited to 80 printable characters, and blank strings normalize to `null` (clear the name). Unknown fields, including `role`, `email`, and `user_id`, fail with `422 VALIDATION_ERROR`. The update is scoped to the verified caller's `user_id`; the role from `user_profiles` and the email from Supabase Auth are never changed here. Database failures and a missing profile row return `503 PROFILE_UNAVAILABLE`. Both roles can read and update their own profile.

The optional `display_name` is included in the login, refresh, and `/auth/me` profile objects. Approved patient listings (`GET /patients`) include `display_name`, and each access request in `GET /clinician-patient-requests` carries optional `clinician_display_name` and `patient_display_name` values for the two linked accounts.

### Authentication flow

1. Signup validates the email, password policy, and role allowlist. Supabase Auth creates the credential identity; the backend creates one profile with the same Auth UUID and selected role.
2. Login verifies credentials through Supabase Auth. The client stores the returned tokens using platform-appropriate secure storage and sends `Authorization: Bearer <access_token>` on protected API calls.
3. FastAPI verifies the bearer token using Supabase Auth's supported `get_user` lookup. Do not trust a decoded-but-unverified JWT or a role sent by the client. Resolve role from `user_profiles` for each authenticated request.
4. Logout invalidates the refresh session where supported and the client clears both access and refresh tokens. Document access-token expiry and refresh behavior for the client.

## Data model and ownership

The SQL migrations implement these concepts:

- **User profile:** `user_id` (primary/foreign key to Supabase Auth user), `role` constrained to `patient | clinician`, optional `display_name` (1–80 trimmed printable characters), and timestamps. Keep email authoritative in Supabase Auth rather than duplicating it unless a concrete query need requires a synchronized copy. The display name is profile data only; authorization continues to use the server-resolved role.
- **Clinician-patient request/relationship:** UUID, `clinician_id`, `patient_id`, status (`pending | approved | rejected | revoked` or an active relationship plus a separate request record), created/updated/responded timestamps. Enforce valid role pairings, prevent duplicate active relationships and ambiguous duplicate pending requests, and ensure only the addressed patient can approve or reject.
- **Ownership fields:** associate vocal calibrations, therapy sessions, and calibrated/generated patient phrases with `patient_id`; attempts inherit patient ownership through their session. Only ownerless uncalibrated phrases remain in the shared public catalogue. Preserve ownership when deriving child-resource access.

Use UUIDs as stable account identifiers. A clinician may request a relationship using a patient's unique ID, but knowing or submitting that ID does not itself authorize reading the patient's records. Only an approved relationship grants clinician access. Patients retain access to their own records and may revoke a clinician relationship.

Because the current backend uses a service-role Supabase client that bypasses RLS, authorization must be enforced in FastAPI service/repository boundaries for every protected read and write. Add database constraints and RLS policies as defense in depth where feasible, but do not assume RLS protects queries issued with the service-role key. Never accept `patient_id`, `clinician_id`, or role from request data as proof of access; derive the caller identity from the verified token and validate relationships on the server.

## Route protection and migration strategy

Route policy:

- Keep liveness (`GET /health`) public.
- Protect account, relationship, session, attempt, calibration, and any patient-specific endpoints.
- Shared uncalibrated phrases and their reference audio remain public. Patient-owned/calibration-dependent phrases are visible to the owner and clinicians with approved relationships. Transient preview is public only when no calibration is supplied.
- Require patients to create/read their own therapy sessions and calibrations. Attempts are submitted by patients; clinicians may read an approved patient's data and perform the existing override action only for an approved patient.
- Ensure an attempt lookup or override is authorized through its owning session and patient, not just by possession of an attempt UUID.

Authentication is not feature-gated: protected endpoints fail closed in every environment. Update CORS if required for the `Authorization` header; do not enable cookie credentials unless the design later adopts cookie-based sessions.

## Implementation phases

1. **Contracts and schema:** implemented profile/relationship/display-name migrations, ownership fields, indexes, constraints, and fixtures. Migrations remain unapplied.
2. **Auth service and account endpoints:** Supabase Auth signup/login/refresh/logout/me and development seeding are implemented; `/profile` reads and updates the authenticated caller's own profile.
3. **Authorization primitives:** verified bearer-token dependencies and role/ownership checks return consistent envelopes.
4. **Approval workflow:** request/list/approve/reject/revoke behavior is implemented; only active approvals grant clinician access.
5. **Protected data APIs:** calibration/session ownership and nested attempt checks are implemented, including clinician-only approved-patient override.
6. **Client/API documentation and rollout:** README and backend context document auth, secure token handling, patient approval, demo setup, and route policy.

## Test and acceptance criteria

- A patient and clinician can sign up with their chosen supported role, log in, retrieve their own profile, and receive usable token responses. Invalid roles and duplicate emails fail safely.
- Demo seeding creates or updates the documented demo identities in a development environment, is repeatable, and cannot run in production.
- Missing, malformed, expired, or invalid bearer tokens cannot access protected routes. Verification uses Supabase Auth's supported user endpoint. Client-supplied role or owner IDs cannot elevate privileges.
- Clinician requests remain pending and reveal no patient records before approval. Only the target patient can approve/reject; after approval the clinician can access only that patient's allowed records. Rejection and revocation deny access immediately.
- Patients cannot read or mutate another patient's sessions, calibrations, or attempts. Clinicians cannot access unlinked patients. Authorization is checked through session/attempt ownership, including override endpoints.
- Public/shared endpoints are explicitly tested as public; all persistent patient-data routes require verified identity plus owner/approved-relationship authorization. Existing non-auth tests are updated for the intended policy without weakening authorization checks.
- Responses preserve the API envelope and avoid leaking whether arbitrary emails/IDs exist. Passwords/tokens do not appear in logs or committed fixtures.

## Security and prototype limitations

Hardcoded demo identities are test fixtures only, not a substitute for authentication. Never hardcode plaintext passwords in source control or ship demo credentials in a production deployment. Use HTTPS outside local development, rate-limit signup/login and relationship requests, apply a password policy, and avoid account-enumeration responses. Supabase service-role credentials remain server-side and are used only for narrowly scoped administrative operations. Before real clinical or patient use, review privacy, retention, audit logging, recovery, account deletion, and applicable compliance requirements; this prototype plan alone does not establish production readiness.
