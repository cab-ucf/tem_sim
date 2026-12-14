# Hermetic web build, same on any host with podman or docker: `docker build -o dist .` writes dist/tem/index.html
# and dist/tem/talos/index.html (the Talos F200X in its lab).
ARG RUST=docker.io/library/rust:1.97.1-slim-trixie@sha256:8e8cf8f7fd54a2d23d5a743b3a03f56e26b6c774276c33fa0595111704ebb15c
FROM ${RUST} AS build
ARG TARGETARCH
RUN apt-get update && apt-get install -y --no-install-recommends curl make python3 && rm -rf /var/lib/apt/lists/*
RUN set -e; case "$TARGETARCH" in \
      amd64) a=x86_64 wb=82d12bb940e2d4e72e0d5605387fc1b8ca179044e012b620f0ce4e7440e8320e bn=e959f2170af4c20c552e9de3a0253704d6a9d2766e8fdb88e4d6ac4bae9388fe ;; \
      arm64) a=aarch64 wb=2ed4351c35dd9440308bbb02767d47ea278efe851a52465300f3c94f5b6c2a87 bn=4b6bd61ba6cd3b18c993b4657d93426c782f9b91b74be0d38018cd8be1319376 ;; \
      *) echo "unsupported arch $TARGETARCH"; exit 1 ;; esac; \
    w=wasm-bindgen-0.2.129-$a-unknown-linux-musl; \
    curl -fsSLo wb.tgz https://github.com/wasm-bindgen/wasm-bindgen/releases/download/0.2.129/$w.tar.gz; \
    curl -fsSLo bn.tgz https://github.com/WebAssembly/binaryen/releases/download/version_123/binaryen-version_123-$a-linux.tar.gz; \
    printf '%s  wb.tgz\n%s  bn.tgz\n' $wb $bn | sha256sum -c; \
    tar xzf wb.tgz -C /usr/local/bin --strip-components=1 $w/wasm-bindgen; \
    tar xzf bn.tgz -C /usr/local/bin --strip-components=2 binaryen-version_123/bin/wasm-opt; \
    rm wb.tgz bn.tgz; \
    rustup target add wasm32-unknown-unknown
WORKDIR /src
COPY . .
# Parallel rustc jobs: each can take ~1 GB; podman's default VM (2 GB) is killed at more than two.
# More memory, more jobs: `--build-arg JOBS=8`.
ARG JOBS=2
ENV CARGO_BUILD_JOBS=$JOBS
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/target make web

FROM scratch
COPY --from=build /src/dist/tem /tem
