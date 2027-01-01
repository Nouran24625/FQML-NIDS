# ProVerif 2.05, the prover behind formal/channel.pv. Kept out of the project image: nothing else needs it.
FROM debian:12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl ocaml-nox ocaml-findlib make python3 \
    && rm -rf /var/lib/apt/lists/*
# the checksum published for 2.05 in the opam repository
RUN curl -fsSL https://bblanche.gitlabpages.inria.fr/proverif/proverif2.05.tar.gz -o /tmp/pv.tgz \
    && echo "4871f53c32ab4a04669a060c4886ba5d9080496963fb980a9a62d2c429ceabc4  /tmp/pv.tgz" | sha256sum -c - \
    && mkdir /opt/pv && tar -xzf /tmp/pv.tgz -C /opt/pv --strip-components=1 && rm /tmp/pv.tgz \
    && cd /opt/pv && ./build -nointeract && install -m755 proverif /usr/local/bin/proverif
WORKDIR /workspace
