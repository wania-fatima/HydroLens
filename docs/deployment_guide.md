# HydroLens deployment guide (POR-1)

Goal: a person who has never seen the project gets the whole system (website + API + database + UniMamba model)
running on a normal computer or a cloud server in **under 30 minutes**. Everything runs in Docker, so nothing
else (Python, Node, PostgreSQL) has to be installed. The model runs on the CPU (POR-3); a GPU is not needed.

## 1. What you need (5 min)

| | Minimum |
|---|---|
| Computer | Windows 10/11, macOS or Linux; 8 GB RAM; 6 GB free disk space |
| Software | [Docker Desktop](https://www.docker.com/products/docker-desktop/) 24 or newer (Linux: Docker Engine + Compose plugin), Git |
| Files | this repository and the trained model file `unimamba_best.pt` (28 MB) |

Start Docker Desktop and wait until it says *Engine running*.

## 2. Get the code and the model (5 min)

```powershell
git clone https://github.com/wania-fatima/HydroLens.git
cd HydroLens
git switch dev
```

The model file is not stored in git (it is a binary). Put it here, with exactly this name:

```
HydroLens/backend/models/unimamba_best.pt
```

(It is `runs/unimamba/best.pt` from the Kaggle training notebook. Kaggle may download it as `best.zip`: that
file **is** the model, do not unzip it, just rename it.)

## 3. Settings (3 min)

```powershell
copy backend\.env.example backend\.env        # macOS/Linux: cp backend/.env.example backend/.env
```

Open `backend/.env` in a text editor and change two values:

| Setting | What to put |
|---|---|
| `POSTGRES_PASSWORD` | any long password (also replace `CHANGE_ME` in `DATABASE_URL` with the same password) |
| `JWT_SECRET` | a long random text, e.g. the output of `python -c "import secrets;print(secrets.token_urlsafe(48))"` |

Leave `MODEL_BACKEND=unimamba`. (`stub` starts a placeholder without the model, for a quick test.)

## 4. Start (10-15 min the first time, seconds afterwards)

From the `HydroLens` folder:

```powershell
docker compose -f docker/docker-compose.yml --env-file backend/.env up -d --build
```

The first build downloads PyTorch (CPU build) and the website's packages. When it finishes:

```powershell
docker compose -f docker/docker-compose.yml --env-file backend/.env ps
```

should list `db`, `backend` and `frontend` as running.

## 5. Open the website (2 min)

Open **https://localhost:3443** (http://localhost:3000 redirects there).

The first time, the browser warns that the certificate is not trusted: the system made its own certificate for
`localhost`. Click **Advanced → Continue to localhost** (Chrome/Edge) or **Advanced → Accept the risk**
(Firefox). The connection is still encrypted (SEC-6). On a real server, use a real certificate (section 7).

Check: the home page's *System status* shows `Model: unimamba-epoch81`, or open
https://localhost:3443/api/v1/health, which should say `"status":"ok","database":"ok"`.

Try it: **Continue as Guest → Upload →** drop an underwater photo **→ Process Image**. The result page shows
the enhanced image and the detected species within a few seconds.

## 6. Everyday use

| Task | Command (from the `HydroLens` folder) |
|---|---|
| Stop | `docker compose -f docker/docker-compose.yml --env-file backend/.env stop` |
| Start again (e.g. after a reboot: start Docker Desktop first) | `docker compose -f docker/docker-compose.yml --env-file backend/.env up -d` |
| See errors | `docker compose -f docker/docker-compose.yml --env-file backend/.env logs backend --tail 50` |
| Update to a new version | `git pull`, then the command of step 4 again |
| Use a newer model | replace `backend/models/unimamba_best.pt`, then the command of step 4 again |

Accounts, results and history are kept in Docker volumes and survive restarts and updates (REL-3). Only
`docker compose ... down -v` deletes them.

## 7. On a cloud server

Same steps on any Linux server with Docker (e.g. 2 vCPU / 8 GB RAM). Then:

1. Open ports 80 and 443 in the firewall, and in `backend/.env` add `HTTPS_PORT=443`; in
   `docker/docker-compose.yml` change the frontend ports to `["80:80", "443:443"]`.
2. Replace the self-signed certificate with a real one for your domain (e.g. Let's Encrypt `certbot certonly
   --standalone -d your.domain`), copied into the `certs` volume as `hydrolens.crt` (full chain) and
   `hydrolens.key`, then restart the frontend container. The system never overwrites an existing certificate.
3. With an NVIDIA GPU, processing is about 50 times faster: set `MODEL_DEVICE=cuda` and install the CUDA build
   of PyTorch in `docker/backend.Dockerfile` (the CPU build is the default because most machines have no GPU).

## 8. Problems

| Symptom | Fix |
|---|---|
| `JWT_SECRET` error when starting | the command needs `--env-file backend/.env` |
| Status shows `Model: …` error / images fail | `backend/models/unimamba_best.pt` is missing or misnamed: put it there and rebuild (step 4) |
| Port 3000 or 3443 already in use | set another port, e.g. `HTTPS_PORT=8443` in `backend/.env`, and rebuild |
| 502 Bad Gateway right after starting | the backend is still starting (migrations, model loading): wait 20 s and reload |
