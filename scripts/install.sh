#!/bin/sh
# One-step interactive installer for ts-voice-agent (Docker Compose or Linux x86_64 bare-metal).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/saikewei/ts-voice-agent/main/scripts/install.sh | sh
#   sh scripts/install.sh [--mode docker|native] [--dir PATH] [--version TAG] [--repo OWNER/REPO] [-y|--non-interactive]
set -eu

REPO=${TS_INSTALL_REPO:-saikewei/ts-voice-agent}
MODE=""
INSTALL_DIR=""
VERSION=${TS_INSTALL_VERSION:-latest}
NON_INTERACTIVE=${TS_INSTALL_NON_INTERACTIVE:-0}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --mode)
      MODE=${2:?--mode requires docker or native}
      shift 2
      ;;
    --dir)
      INSTALL_DIR=${2:?--dir requires a path}
      shift 2
      ;;
    --version)
      VERSION=${2:?--version requires a tag or latest}
      shift 2
      ;;
    --repo)
      REPO=${2:?--repo requires owner/repo}
      shift 2
      ;;
    -y|--yes|--non-interactive)
      NON_INTERACTIVE=1
      shift 1
      ;;
    -h|--help)
      cat <<'EOF'
Usage: install.sh [OPTIONS]

Options:
  --mode <docker|native>   Install mode (Docker Compose or Linux x86_64 binary)
  --dir <path>             Target installation directory
  --version <tag|latest>   Release version tag (default: latest)
  --repo <owner/repo>      GitHub repository (default: saikewei/ts-voice-agent)
  -y, --non-interactive    Do not prompt /dev/tty; read options from environment
  -h, --help               Show this help
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

say() {
  printf '%s\n' "$*"
}

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "Required command not found: $1"
}

has_tty() {
  ( exec </dev/tty >/dev/tty ) 2>/dev/null
}

prompt() {
  _p_var=$1
  _p_msg=$2
  _p_default=${3:-}
  _p_secret=${4:-0}
  _p_val=""

  if [ "$NON_INTERACTIVE" != "1" ] && has_tty; then
    if [ -n "$_p_default" ]; then
      printf '%s [%s]: ' "$_p_msg" "$_p_default" >/dev/tty
    else
      printf '%s: ' "$_p_msg" >/dev/tty
    fi
    if [ "$_p_secret" = "1" ] && command -v stty >/dev/null 2>&1; then
      stty -echo </dev/tty 2>/dev/null || true
      IFS= read -r _p_val </dev/tty || _p_val=""
      stty echo </dev/tty 2>/dev/null || true
      printf '\n' >/dev/tty
    else
      IFS= read -r _p_val </dev/tty || _p_val=""
    fi
  fi

  if [ -z "$_p_val" ]; then
    _p_val=$_p_default
  fi
  eval "$_p_var=\$_p_val"
}

prompt_yes_no() {
  _yn_var=$1
  _yn_msg=$2
  _yn_default=$3
  _yn_ans=""
  prompt _yn_ans "$_yn_msg (y/n)" "$_yn_default" 0
  case "$_yn_ans" in
    y|Y|yes|YES|true|1) eval "$_yn_var=true" ;;
    *) eval "$_yn_var=false" ;;
  esac
}

download_file() {
  _url=$1
  _dest=$2
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --retry-delay 2 -o "$_dest" "$_url"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$_dest" "$_url"
  else
    fail "curl or wget is required to download files"
  fi
}

fetch_text() {
  _url=$1
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 --retry-delay 2 "$_url"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- "$_url"
  else
    fail "curl or wget is required"
  fi
}

# Validate single-line env values cleanly (no control chars/newlines).
sanitize_single_line() {
  printf '%s' "$1" | tr -d '\r\n'
}

quote_env() {
  _raw=$(sanitize_single_line "$1")
  if [ -z "$_raw" ]; then
    return 0
  fi
  case "$_raw" in
    *[!A-Za-z0-9_./:@+-]*)
      _escaped=$(printf '%s' "$_raw" | sed "s/'/'\\\\''/g")
      printf "'%s'" "$_escaped"
      ;;
    *)
      printf '%s' "$_raw"
      ;;
  esac
}

say ""
say "=== ts-voice-agent Installer ==="
say ""

if [ -z "$MODE" ]; then
  if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
    _default_mode=1
  else
    _default_mode=2
  fi
  say "Select deployment mode:"
  say "  1) Docker Compose (recommended: 256MB cap, isolated, auto-restart)"
  say "  2) Linux x86_64 Bare-Metal (green binary + models, optional systemd)"
  prompt _choice "Choice (1 or 2)" "$_default_mode" 0
  case "$_choice" in
    1|docker|Docker) MODE=docker ;;
    2|native|bare|baremetal) MODE=native ;;
    *) fail "Invalid selection: $_choice" ;;
  esac
fi

case "$MODE" in
  docker)
    need_cmd docker
    docker compose version >/dev/null 2>&1 || fail "Docker Compose plugin ('docker compose') is required"
    _default_dir="$PWD/ts-voice-agent"
    ;;
  native)
    _os=$(uname -s)
    _arch=$(uname -m)
    [ "$_os" = "Linux" ] || fail "Bare-metal installer currently supports Linux only (detected $_os)"
    [ "$_arch" = "x86_64" ] || fail "Bare-metal tarball currently supports Linux x86_64 only (detected $_arch)"
    need_cmd tar
    if command -v ldd >/dev/null 2>&1; then
      _glibc_ver=$(ldd --version 2>&1 | head -n 1 | sed -n 's/.* \([0-9][0-9]*\.[0-9][0-9]*\)$/\1/p')
      if [ -n "$_glibc_ver" ]; then
        _glibc_ok=$(awk -v v="$_glibc_ver" 'BEGIN { split(v, a, "."); print ((a[1] > 2) || (a[1] == 2 && a[2] >= 35)) ? "yes" : "no" }')
        if [ "$_glibc_ok" != "yes" ]; then
          say "WARNING: Detected glibc $_glibc_ver (< 2.35). Prebuilt bare-metal binaries target Ubuntu 22.04+ / Debian 12+ (glibc >= 2.35); consider Docker mode on older hosts."
        fi
      fi
    fi
    if [ "$(id -u)" -eq 0 ]; then
      _default_dir="/opt/ts-voice-agent"
    else
      _default_dir="$HOME/.local/share/ts-voice-agent"
    fi
    ;;
  *)
    fail "Unsupported mode: $MODE (expected docker or native)"
    ;;
esac

if [ -z "$INSTALL_DIR" ]; then
  prompt INSTALL_DIR "Install directory" "$_default_dir" 0
fi

# Collect essential TeamSpeak & DashScope parameters (allow pre-set env vars in non-interactive runs).
prompt TS_SERVER_ADDRESS "TeamSpeak 3 server address (host:port)" "${TS_SERVER_ADDRESS:-}" 0
[ -n "$TS_SERVER_ADDRESS" ] || fail "TS_SERVER_ADDRESS is required"

prompt TS_SERVER_PASSWORD "TeamSpeak 3 server password (optional)" "${TS_SERVER_PASSWORD:-}" 1
prompt TS_CHANNEL "Target TS3 channel name (optional, empty = default channel)" "${TS_CHANNEL:-}" 0
prompt TS_NICKNAME "Bot nickname in TeamSpeak (3-30 chars)" "${TS_NICKNAME:-小爱同学}" 0
prompt DASHSCOPE_API_KEY "Alibaba Cloud DashScope API Key (sk-...)" "${DASHSCOPE_API_KEY:-}" 1
[ -n "$DASHSCOPE_API_KEY" ] || fail "DASHSCOPE_API_KEY is required"

prompt_yes_no _enable_remote_web "Allow remote access to the Web Console (instead of 127.0.0.1 only)?" "n"
if [ "$_enable_remote_web" = "true" ]; then
  prompt TS_WEB_TOKEN "Web Console Bearer Token (recommended when exposed)" "${TS_WEB_TOKEN:-}" 1
  if [ "$MODE" = "docker" ]; then
    TS_WEB_BIND="0.0.0.0"
    TS_WEB_LISTEN="0.0.0.0:8095"
  else
    TS_WEB_BIND="0.0.0.0"
    TS_WEB_LISTEN="0.0.0.0:8095"
  fi
else
  TS_WEB_TOKEN=${TS_WEB_TOKEN:-}
  TS_WEB_BIND="127.0.0.1"
  TS_WEB_LISTEN="127.0.0.1:8095"
fi

prompt_yes_no TS_MUSIC_BOT_ENABLED "Do you have a TS3AudioBot in your channel for voice song requests?" "${TS_MUSIC_BOT_ENABLED:-n}"

if [ "$TS_WEB_BIND" = "0.0.0.0" ]; then
  _display_web_url="http://<your-server-ip>:8095"
else
  _display_web_url="http://127.0.0.1:8095"
fi

mkdir -p "$INSTALL_DIR" "$INSTALL_DIR/data"

if [ "$MODE" = "docker" ]; then
  # Container runs as UID 10001; make sure bind-mounted data/ is writable.
  if [ "$(id -u)" -eq 0 ]; then
    chown -R 10001:10001 "$INSTALL_DIR/data"
  else
    chmod 0777 "$INSTALL_DIR/data" 2>/dev/null || true
  fi

  _ref="$VERSION"
  if [ "$_ref" = "latest" ]; then
    _ref="main"
    IMAGE_TAG="latest"
  else
    IMAGE_TAG="$VERSION"
  fi
  _compose_url="https://raw.githubusercontent.com/${REPO}/${_ref}/docker-compose.yml"
  say "Downloading docker-compose.yml from ${_compose_url}..."
  download_file "$_compose_url" "$INSTALL_DIR/docker-compose.yml"
else
  if [ "$VERSION" = "latest" ]; then
    say "Resolving latest release tag from GitHub..."
    _resolved_url=""
    if command -v curl >/dev/null 2>&1; then
      _resolved_url=$(curl -fsSL -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" 2>/dev/null || true)
    fi
    case "$_resolved_url" in
      */releases/tag/*)
        VERSION=$(printf '%s\n' "$_resolved_url" | sed 's|.*/releases/tag/||')
        ;;
    esac
    if [ "$VERSION" = "latest" ] || [ -z "$VERSION" ]; then
      _api_json=$(fetch_text "https://api.github.com/repos/${REPO}/releases/latest" || true)
      VERSION=$(printf '%s\n' "$_api_json" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)
    fi
    [ -n "$VERSION" ] && [ "$VERSION" != "latest" ] || fail "Could not determine latest release tag from GitHub; pass --version <tag>"
    say "Latest release tag: ${VERSION}"
  fi

  _bundle="ts-voice-agent-${VERSION}-linux-x86_64"
  _tar_url="https://github.com/${REPO}/releases/download/${VERSION}/${_bundle}.tar.gz"
  _sha_url="${_tar_url}.sha256"
  _tmp_dir=$(mktemp -d)
  trap 'rm -rf "$_tmp_dir"' EXIT INT TERM

  say "Downloading ${_bundle}.tar.gz..."
  download_file "$_tar_url" "$_tmp_dir/${_bundle}.tar.gz"
  if download_file "$_sha_url" "$_tmp_dir/${_bundle}.tar.gz.sha256" 2>/dev/null && command -v sha256sum >/dev/null 2>&1; then
    say "Verifying SHA-256 checksum..."
    (cd "$_tmp_dir" && sha256sum -c "${_bundle}.tar.gz.sha256")
  fi

  tar -xzf "$_tmp_dir/${_bundle}.tar.gz" -C "$_tmp_dir"
  cp "$_tmp_dir/${_bundle}/ts-voice-agent" "$INSTALL_DIR/ts-voice-agent"
  chmod 0755 "$INSTALL_DIR/ts-voice-agent"
  rm -rf "$INSTALL_DIR/lib" "$INSTALL_DIR/models"
  cp -a "$_tmp_dir/${_bundle}/lib" "$INSTALL_DIR/lib"
  cp -a "$_tmp_dir/${_bundle}/models" "$INSTALL_DIR/models"
  cp "$_tmp_dir/${_bundle}/.env.example" "$INSTALL_DIR/.env.example" 2>/dev/null || true
  IMAGE_TAG="$VERSION"
fi

_env_file="$INSTALL_DIR/.env"
if [ -f "$_env_file" ]; then
  _backup="${_env_file}.bak.$(date +%Y%m%d%H%M%S)"
  cp "$_env_file" "$_backup"
  say "Existing .env backed up to $_backup"
fi

cat >"$_env_file" <<EOF
# Generated by ts-voice-agent install.sh
TS_SERVER_ADDRESS=$(quote_env "$TS_SERVER_ADDRESS")
TS_SERVER_PASSWORD=$(quote_env "${TS_SERVER_PASSWORD:-}")
TS_CHANNEL=$(quote_env "${TS_CHANNEL:-}")
TS_NICKNAME=$(quote_env "$TS_NICKNAME")

DASHSCOPE_API_KEY=$(quote_env "$DASHSCOPE_API_KEY")

TS_STORE_BACKEND=auto
TS_MUSIC_BOT_ENABLED=${TS_MUSIC_BOT_ENABLED}

TS_WEB_ENABLED=true
TS_WEB_BIND=${TS_WEB_BIND}
TS_WEB_PORT=8095
TS_WEB_LISTEN=${TS_WEB_LISTEN}
TS_WEB_TOKEN=$(quote_env "${TS_WEB_TOKEN:-}")
EOF

if [ "$MODE" = "docker" ]; then
  cat >>"$_env_file" <<EOF
IMAGE_TAG=$(quote_env "$IMAGE_TAG")
TS_HOST_DATA_DIR=$(quote_env "$INSTALL_DIR/data")
EOF
else
  cat >>"$_env_file" <<EOF
TS_DATA_DIR=$(quote_env "$INSTALL_DIR/data")
TS_MODELS_DIR=$(quote_env "$INSTALL_DIR/models")
TS_IDENTITY_PATH=$(quote_env "$INSTALL_DIR/data/identity.key")
TS_KEYWORDS_PATH=$(quote_env "$INSTALL_DIR/data/keywords.txt")
EOF
fi
chmod 0600 "$_env_file"

if [ "$MODE" = "docker" ]; then
  say "Pulling image and starting ts-voice-agent..."
  docker compose --project-directory "$INSTALL_DIR" --env-file "$_env_file" pull
  docker compose --project-directory "$INSTALL_DIR" --env-file "$_env_file" up -d
  say ""
  say "Installation complete (Docker Compose)!"
  say "  Directory : $INSTALL_DIR"
  say "  Web UI    : ${_display_web_url}"
  say "  Logs      : cd \"$INSTALL_DIR\" && docker compose logs -f"
  say "  Restart   : cd \"$INSTALL_DIR\" && docker compose restart"
else
  say "Running smoke test against bundled models..."
  TS_MODELS_DIR="$INSTALL_DIR/models" "$INSTALL_DIR/ts-voice-agent" --smoke-test

  cat >"$INSTALL_DIR/start.sh" <<EOF
#!/bin/sh
set -eu
cd "$INSTALL_DIR"
exec "$INSTALL_DIR/ts-voice-agent" "\$@"
EOF
  chmod 0755 "$INSTALL_DIR/start.sh"

  if [ "$(id -u)" -eq 0 ] && command -v systemctl >/dev/null 2>&1 && [ -d /etc/systemd/system ]; then
    _install_systemd=""
    prompt_yes_no _install_systemd "Install and start systemd service (ts-voice-agent.service)?" "y"
    if [ "$_install_systemd" = "true" ]; then
      cat >/etc/systemd/system/ts-voice-agent.service <<EOF
[Unit]
Description=TeamSpeak 3 Voice AI Agent
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${INSTALL_DIR}
EnvironmentFile=${INSTALL_DIR}/.env
ExecStart=${INSTALL_DIR}/ts-voice-agent
Restart=on-failure
RestartSec=5
MemoryMax=256M
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
EOF
      systemctl daemon-reload
      systemctl enable --now ts-voice-agent.service
      say ""
      say "Installation complete (systemd service running)!"
      say "  Status : systemctl status ts-voice-agent"
      say "  Logs   : journalctl -u ts-voice-agent -f"
      say "  Web UI : ${_display_web_url}"
      exit 0
    fi
  fi

  say ""
  say "Installation complete (Linux x86_64 binary)!"
  say "  Directory : $INSTALL_DIR"
  say "  Start     : \"$INSTALL_DIR/start.sh\""
  say "  Web UI    : ${_display_web_url}"
fi
