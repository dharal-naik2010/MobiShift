// Jenkins declarative pipeline for MobiShift: mirrors .github/workflows/ci.yml
pipeline {
  agent any

  options {
    timestamps()
    timeout(time: 30, unit: 'MINUTES')
    buildDiscarder(logRotator(numToKeepStr: '10'))
    disableConcurrentBuilds()
  }

  triggers {
    pollSCM('H/5 * * * *')
  }

  environment {
    IMAGE = "mobishift:jenkins-${env.BUILD_NUMBER}"
    PIP_DEFAULT_TIMEOUT = "60"
    PIP_RETRIES = "5"
  }

  stages {
    stage('Lint') {
      agent { docker { image 'python:3.12-slim'; args '-v pip-cache:/root/.cache/pip'; reuseNode true } }
      steps {
        sh 'pip install --quiet ruff && ruff check .'
      }
    }

    stage('Test') {
      agent { docker { image 'python:3.12-slim'; args '-v pip-cache:/root/.cache/pip'; reuseNode true } }
      steps {
        sh '''
          apt-get update -qq && apt-get install -y -qq libgomp1 >/dev/null
          pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
          pip install --quiet -r requirements.txt "scikit-learn==1.9.1"
          mkdir -p reports
          pytest -q --junitxml=reports/junit.xml
        '''
      }
      post {
        always { junit 'reports/junit.xml' }
      }
    }

    stage('Build image') {
      steps {
        sh 'docker build -t "$IMAGE" .'
      }
    }

    stage('Smoke test') {
      steps {
        sh '''
          docker rm -f mobishift-smoke >/dev/null 2>&1 || true
          docker run -d --name mobishift-smoke "$IMAGE"
          for i in $(seq 1 30); do
            if docker exec mobishift-smoke python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)"; then
              echo "healthy after $((i * 2))s"; exit 0
            fi
            sleep 2
          done
          docker logs mobishift-smoke; exit 1
        '''
      }
      post {
        always { sh 'docker rm -f mobishift-smoke >/dev/null 2>&1 || true' }
      }
    }
  }

  post {
    success { echo "MobiShift pipeline passed: ${env.IMAGE}" }
    failure { echo 'Pipeline failed: open the red stage to read its log' }
  }
}
