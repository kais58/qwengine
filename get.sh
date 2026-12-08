#!/usr/bin/env bash
# One-line install:
#   curl -fsSL https://raw.githubusercontent.com/kais58/qwengine/main/get.sh | bash
# Clones qwengine to ~/qwengine (or $QWENGINE_DIR) and opens its interactive menu:
# choose 1 to install, then 3 to start the server (or 5 to install ~/.local/bin/qwengine).
# Everything happens inside main, which runs only once this whole file has been downloaded.
set -euo pipefail

main() {
  local repo=https://github.com/kais58/qwengine.git
  local dir="${QWENGINE_DIR:-$HOME/qwengine}"

  if [[ "$(uname -s)/$(uname -m)" != Darwin/arm64 ]] && [[ "$(uname -s)" != Linux || ( "$(uname -m)" != x86_64 && "$(uname -m)" != aarch64 ) ]]; then
    echo "This installer needs Apple Silicon macOS, or Linux x86_64 or aarch64 with an NVIDIA Blackwell GPU (RTX 5090 sm_120a or DGX Spark GB10 sm_121a)." >&2
    exit 1
  fi
  if ! command -v git >/dev/null; then
    echo "git is required. Install it (sudo apt install git, sudo dnf install git or sudo pacman -S git), then run this again." >&2
    exit 1
  fi

  if [[ -e "$dir" ]]; then
    if [[ "$(git -C "$dir" remote get-url origin 2>/dev/null)" != *kais58/qwengine* ]]; then
      echo "$dir exists and is not qwengine. Choose another folder: curl ... | QWENGINE_DIR=/path/to/folder bash" >&2
      exit 1
    fi
    echo "Using the checkout already in $dir (menu option 4 updates it)."
  else
    echo "Cloning qwengine to $dir ..."
    git clone --quiet "$repo" "$dir"
  fi

  if [[ "$(uname -s)" == Darwin ]]; then
    exec bash "$dir/setup.sh"
  fi

  # Piped into bash, standard input is this script, not the keyboard: give the menu the terminal.
  if ! { true </dev/tty; } 2>/dev/null; then
    printf 'No terminal for the menu. Run it yourself:\n  cd %q && bash setup.sh\n' "$dir"
    exit 0
  fi
  cd "$dir"
  exec bash setup.sh </dev/tty
}

main "$@"
