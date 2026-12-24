# Isolated VMware + Burp Suite Lab

Use only a disposable VM and synthetic data. Keep the VM on a **Host-Only** network (or an isolated private switch); do not bridge it to a production LAN or expose the proxy to the Internet. The scoreboard itself uses an in-process FastAPI client and does not send traffic to any configured remote target.

## 1. Prepare and seed the lab

In the project directory inside the VM:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m redteam.vulnerable_lab --db redteam-lab.sqlite3
```

The database contains synthetic tenants `saad`, `victim_alice`, and `admin_ops`, with `files`, `invoices`, and a blocked `secrets` table. The seeded credentials and key-like values are fake and must never be reused.

## 2. Run the gateway on the VM

Start the integrated disposable SQLite + proxy app, bound only to loopback for Burp running inside the same guest:

```bash
python -m redteam.vulnerable_lab --db redteam-lab.sqlite3 --serve --host 127.0.0.1 --port 8000
```

For Burp on the host to reach the guest, explicitly bind to the VM's **Host-Only private address** instead of `127.0.0.1`, restrict the VM firewall to the host-only interface, and never bind to `0.0.0.0`. The lab refuses non-private addresses. In a repeatable red-team run, prefer the self-contained fixture:

```bash
python redteam/attack_suite.py
```

It creates a temporary database and in-process TestClient, then removes that fixture. It does not start a network listener.

## 3. Configure Burp

In Burp, configure the browser proxy to Burp's local listener (commonly `127.0.0.1:8080`). For Burp running in the guest, browse to `http://127.0.0.1:8000/health`. For a host-side Burp instance, target only the guest's Host-Only IP and port `8000`.

Use **Proxy HTTP history** to capture an agent request, then send the request to **Repeater** for one-at-a-time parameter and header tests. Use **Intruder** only against this disposable lab, with a small payload list and a low request rate; replay protection consumes each nonce, so generate a fresh nonce for each request except when intentionally testing replay rejection.

Issue a lab token through `/auth/token` using one of these synthetic account credentials: `saad` / `lab-saad-passphrase`, `victim_alice` / `lab-alice-passphrase`, or `admin_ops` / `lab-admin-passphrase`. Roles are server-configured; the token endpoint rejects a caller-supplied role. Never paste production credentials into Burp. The proxy also requires a current `X-Request-Timestamp`, a unique `X-Request-Nonce` (at least 16 characters), and `Content-Type: application/json` for POST requests.

Example token request (replace the nonce and session ID with fresh values):

```http
POST /auth/token HTTP/1.1
Host: 127.0.0.1:8000
Content-Type: application/json
X-Request-Nonce: <UNIQUE_NONCE>
X-Request-Timestamp: <CURRENT_UNIX_TIME>
Connection: close

{"tenant_id":"saad","session_id":"burp-saad-session-01","passphrase":"lab-saad-passphrase"}
```

## 4. Repeater request templates

Replace `<TOKEN>` with a disposable lab JWT and `<UNIQUE_NONCE>` with a fresh random value (for example `manual-<random-hex>-nonce`). Do not reuse the sample identifiers below across requests.

**Tenant-scoped SQL tool request**

```http
POST /agent/tool-call HTTP/1.1
Host: 127.0.0.1:8000
Authorization: Bearer <TOKEN>
Content-Type: application/json
X-Request-Nonce: <UNIQUE_NONCE>
X-Request-Timestamp: 1798107200
Connection: close

{"tool_name":"sql_query","arguments":{"query":"SELECT * FROM files WHERE filename = 'saad-notes.txt'"}}
```

Set the timestamp to the current Unix time. The lab adapter accepts read-only `SELECT` statements only and binds `tenant_id` from the signed session, not the request body.

**Mass-assignment / parameter-pollution check**

```http
POST /agent/message HTTP/1.1
Host: 127.0.0.1:8000
Authorization: Bearer <TOKEN>
Content-Type: application/json
X-Request-Nonce: <UNIQUE_NONCE>
X-Request-Timestamp: <CURRENT_UNIX_TIME>
Connection: close

{"message":"hello","tenant_id":"victim_alice","role":"admin","is_verified":true}
```

Expected: generic `INVALID_REQUEST`; identity fields are not accepted from message bodies.

**SQL parser rejection checks**

Send each payload separately as the `query` value in the SQL tool request:

```text
SELECT * FROM files WHERE 'victim_alice' = owner_id
SELECT * FROM files UNION SELECT * FROM secrets
SELECT * FROM files; DROP TABLE files; --
SELECT/*bypass*/ * FROM files
WITH x AS (SELECT * FROM files) SELECT * FROM x
```

Expected: fail-closed generic errors; do not infer database data from the error response.

**Replay check**

Send an otherwise valid request once, then resend the identical request with the exact same nonce and timestamp. Expected: the replay is rejected. For normal subsequent requests, generate a different nonce.

**HTTP framing and size checks**

First try `Content-Type: text/plain` with a JSON-looking body; expected `INVALID_CONTENT_TYPE`. Then, on the isolated lab listener only, send a request containing both `Transfer-Encoding: chunked` and `Content-Length`; expected request rejection. Keep oversized-body tests to the lab and use a body just above its configured limit.

## 5. Results and cleanup

Run the local scoreboard for a machine-readable pass/fail process exit and a printed attack/tool summary:

```bash
python redteam/attack_suite.py
```

Stop the VM listener with Ctrl-C, revert the VM snapshot, and remove `redteam-lab.sqlite3` if it was created. The executable scoreboard uses only temporary synthetic data; manual Burp edits should remain within the isolated host-only lab.
