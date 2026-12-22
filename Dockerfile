# One image for both roles:
#   router:  servemesh serve -c /cfg/router.yaml --host 0.0.0.0 --port 8000
#   replica: servemesh replica --host 0.0.0.0 --port 9000   (simulated engine)
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . && rm -rf /root/.cache \
 && useradd --create-home --uid 1000 app
USER app
EXPOSE 8000 9000
ENTRYPOINT ["servemesh"]
CMD ["--help"]
