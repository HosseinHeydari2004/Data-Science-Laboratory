FROM node:24-bookworm-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
ENV LAB_API_URL=http://backend:8000 NEXT_TELEMETRY_DISABLED=1
RUN npm run build
FROM node:24-bookworm-slim
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 LAB_API_URL=http://backend:8000
COPY --from=build /app ./
USER node
EXPOSE 3000
CMD ["npm","start","--","--hostname","0.0.0.0"]
