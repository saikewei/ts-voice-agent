# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities, exposed credentials, or exploit details.

Instead, report vulnerabilities privately via:
- **GitHub Security Advisories** ("Report a vulnerability" under the repository Security tab), or
- Email to the maintainer at `saikewei27@gmail.com`.

Include steps to reproduce, affected version or commit SHA, and potential impact. You will receive an initial response as soon as possible.

## Sensitive Files & Credentials

Never commit or share the following runtime files:

- `.env` / `.env.*` (contains `DASHSCOPE_API_KEY`, `TS_SERVER_PASSWORD`, `TS_CHANNEL_PASSWORD`, `REDIS_PASSWORD`, `TS_WEB_TOKEN`)
- `config.toml`
- `data/identity.key` (TeamSpeak 3 private identity keypair)

All configuration debug logging in `src/config.rs` redacts secret fields automatically.

## Deployment Hardening

The default [docker-compose.yml](docker-compose.yml) and [Dockerfile](Dockerfile) apply the following baseline protections:

- Runs as non-root user `10001:10001` (`app`) with `read_only: true`, `cap_drop: ALL`, and `no-new-privileges:true`.
- Writes runtime state only to `/app/data` and a bounded `/tmp` `tmpfs` (`32m,noexec,nosuid,nodev`).
- Binds the embedded Web Console exclusively to host loopback (`127.0.0.1:8095`). Expose it remotely only over a private overlay network (such as Tailscale Serve) or an authenticated TLS reverse proxy, and configure a strong `TS_WEB_TOKEN`.

## Voice Cloning & Audio Buffer Privacy

When voice cloning is enabled (`TS_VOICE_CLONE_ENABLED=true`):

- Recent decoded channel speech (up to 15 seconds per speaker, capped at 8 LRU speakers in RAM) is kept **strictly in process memory**—never written to disk or Redis.
- Buffers are evicted automatically when a client leaves server view, after 30 minutes of inactivity, or upon disconnect/restart.
- Audio samples are uploaded to the DashScope `voice-enrollment` API **only** when explicitly triggered via `#clone`, a voice tool call, or the Web Console.
- Operators or users can disable audio buffering at runtime via the Web Console toggle (`voice_clone_enabled`) or `TS_VOICE_CLONE_ENABLED=false`.
