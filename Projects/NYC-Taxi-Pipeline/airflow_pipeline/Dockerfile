# Based on the official Airflow image
FROM apache/airflow:2.8.1-python3.11

USER root

# Install system packages as root (JDK for PySpark)
RUN apt-get update && \
    apt-get install -y openjdk-17-jdk && \
    apt-get clean

# Set JAVA_HOME
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# Set working directory
WORKDIR /opt/airflow

# Switch to airflow user to install Python packages
USER airflow
COPY requirements.txt .
# Remove unused optional async AWS SDK from the base image.
# Its legacy botocore constraint conflicts with the NYC V2 SDK.
RUN python -m pip uninstall -y aiobotocore \
    && python -m pip install -r requirements.txt \
    && python -m pip check


USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends openssh-client curl unzip ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Pin the binary AND its official release checksum; never curl | shell.
RUN set -eux; \
    arch="$(dpkg --print-architecture)"; \
    case "$arch" in \
      amd64) sha=364c6ee08b0cb8fcbb28a115aacb2aa48e88abc56c149170bd65c2f75d98ea8d ;; \
      arm64) sha=190037f64695556ac75965c00da5d85b3663f38553d909e9a51c4490cba4b6c1 ;; \
      *) echo "Unsupported Terraform architecture" >&2; exit 1 ;; \
    esac; \
    zip="/tmp/terraform.zip"; \
    curl -fsSL --retry 3 "https://releases.hashicorp.com/terraform/1.14.6/terraform_1.14.6_linux_${arch}.zip" -o "$zip"; \
    echo "$sha  $zip" | sha256sum -c -; \
    unzip -q "$zip" terraform -d /usr/local/bin; \
    rm -f "$zip"; \
    CHECKPOINT_DISABLE=1 terraform version

USER airflow

# Copy project files into image
COPY dags /opt/airflow/dags
COPY scripts /opt/airflow/scripts
COPY config /opt/airflow/config