#!/bin/bash

if [ -z "$1" ]; then
  echo "Usage: $0 <example_name>"
  exit 1
fi

uiapp run "examples/$1" --port 8505 --ssl-cert ssl/cert.pem --ssl-key ssl/key.pem