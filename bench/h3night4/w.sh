MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -u root -- "$@" | tr -d '\0' | grep -v "wsl topology"
