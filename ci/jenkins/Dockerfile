# Local Jenkins controller for practice: Jenkins LTS + Docker CLI + pipeline plugins
FROM jenkins/jenkins:lts-jdk21

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends docker-cli \
 && rm -rf /var/lib/apt/lists/*

USER jenkins
RUN jenkins-plugin-cli --plugins \
      workflow-aggregator git docker-workflow pipeline-stage-view junit timestamper
