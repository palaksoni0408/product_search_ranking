# Supports linux/amd64 and linux/arm64 (Oracle Cloud ARM).
# Pin digest for reproducibility: docker inspect --format '{{index .RepoDigests 0}}' nginx:1.25-alpine
ARG TARGETPLATFORM
FROM --platform=${TARGETPLATFORM} nginx:1.25-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html app.js style.css /usr/share/nginx/html/
EXPOSE 80
