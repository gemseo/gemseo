ARG FEDORA_VERSION=46@sha256:78bb31de333664aa76c4bf54306791cd294c0bd4fbcfc4346e2286261de544c4

FROM fedora:$FEDORA_VERSION

RUN  dnf -y --setopt=install_weak_deps=False --nodocs update \
  && dnf -y --setopt=install_weak_deps=False --nodocs install \
                    python-unversioned-command \
                    python311 \
                    python312 \
                    python313 \
                    python314 \
                    graphviz \
                    git \
                    just \
                    uv \
  && dnf clean all
