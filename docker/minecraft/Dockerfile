# Owner supplies a compatible reviewed Java runtime image and licensed server JAR separately.
ARG JAVA_IMAGE
FROM ${JAVA_IMAGE}
USER root
RUN groupadd --gid 10001 skybot && useradd --uid 10001 --gid 10001 --no-create-home skybot
COPY docker/minecraft/entrypoint.sh /entrypoint.sh
RUN chmod 0555 /entrypoint.sh
WORKDIR /data
USER 10001:10001
ENTRYPOINT ["/entrypoint.sh"]
