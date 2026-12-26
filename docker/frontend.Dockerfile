FROM node:22-alpine AS build
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ .
RUN npm run build

FROM nginx:1.27-alpine
RUN apk add --no-cache openssl && rm /etc/nginx/conf.d/default.conf
ENV HTTPS_PORT=3443
COPY docker/nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --chmod=755 docker/gen-cert.sh /docker-entrypoint.d/15-gen-cert.sh
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80 443
