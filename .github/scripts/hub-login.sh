#!/usr/bin/env bash
# hub-login.sh NAME: let docker push to the container image NAME of the Hub (cr.hf.co/noeflandre/NAME). The token
# comes from the Hub's trusted publisher for this repository (GitHub OIDC): no secret is stored.
set -euo pipefail
HF_OIDC_RESOURCE="containers/NoeFlandre/$1" uvx --from huggingface-hub==2.8.0 hf auth token |
  docker login cr.hf.co -u oauth2 --password-stdin
