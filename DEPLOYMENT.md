# Deployment Guide - Resume Classification System

## Overview
This guide covers multiple deployment options for the Resume Classification Streamlit application.

## Prerequisites
- Python 3.10+
- All dependencies from `requirements.txt` installed
- Model files in `models/` directory (provided)

## Local Development

### Running Locally
```bash
streamlit run app.py
```
Application will be available at `http://localhost:8501`

### Configuration
The app uses `.streamlit/config.toml` for Streamlit settings:
- Theme customization
- Performance optimization
- Telemetry disabled

---

## Deployment Options

### Option 1: Streamlit Cloud (Recommended for Quick Deployment)

**Easiest option - Free tier available**

1. Push code to GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click "New app"
4. Select your GitHub repo and main file (`app.py`)
5. Deploy!

**Benefits:**
- Free hosting (community tier)
- Automatic updates from GitHub
- Built-in HTTPS
- Minimal configuration

**Deployment file:** `.streamlit/config.toml` (already created)

---

### Option 2: Docker Container (Production-Ready)

**For self-hosted deployments**

#### Build and Run Locally
```bash
# Build image
docker build -t resume-classifier:latest .

# Run container
docker run -p 8501:8501 resume-classifier:latest
```

#### Using Docker Compose
```bash
docker-compose up -d
```

Access at: `http://localhost:8501`

#### Push to Registry (AWS ECR, Docker Hub, etc.)
```bash
# Tag image
docker tag resume-classifier:latest your-registry/resume-classifier:latest

# Push
docker push your-registry/resume-classifier:latest
```

**Files provided:**
- `Dockerfile` - Container configuration
- `docker-compose.yml` - Multi-container orchestration
- `.dockerignore` - Exclude unnecessary files

---

### Option 3: AWS Deployment

#### AWS App Runner (Easiest)
1. Push Docker image to AWS ECR
2. Create App Runner service
3. Select ECR image
4. Configure settings
5. Deploy!

#### AWS ECS + ALB
1. Push to ECR
2. Create ECS cluster
3. Create task definition with Docker image
4. Configure Application Load Balancer
5. Deploy service

#### AWS EC2
1. Launch EC2 instance
2. Install Docker: `sudo apt-get install docker.io`
3. Pull and run container
4. Configure security groups for port 8501

---

### Option 4: Heroku Deployment

```bash
# Login to Heroku
heroku login

# Create app
heroku create resume-classifier

# Deploy
git push heroku main

# View logs
heroku logs --tail
```

Add `Procfile`:
```
web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

---

### Option 5: Azure Container Instances

```bash
# Create container registry
az acr create --resource-group <group> --name <registry> --sku Basic

# Build and push
az acr build --registry <registry> --image resume-classifier:latest .

# Deploy container instance
az container create \
  --resource-group <group> \
  --name resume-classifier \
  --image <registry>.azurecr.io/resume-classifier:latest \
  --ports 8501 \
  --cpu 1 \
  --memory 1
```

---

## Production Checklist

- [x] All dependencies installed and compatible
- [x] Model files present and accessible
- [x] `.streamlit/config.toml` configured
- [x] `.gitignore` excludes sensitive files
- [x] Error handling enabled with minimal details
- [x] Telemetry disabled
- [x] Docker configuration ready

### Additional Recommendations

1. **Environment Variables**
   Create `.env` file for sensitive data (not in git):
   ```
   MODEL_PATH=models/
   LOG_LEVEL=error
   ```

2. **Health Checks**
   - Docker container includes health check
   - Monitor at `/_stcore/health` endpoint

3. **Logging**
   - Set `logger.level = "error"` in config.toml
   - Redirect logs to external service in production

4. **Security**
   - Use HTTPS (automatic with Streamlit Cloud)
   - Add authentication if needed
   - Validate file uploads

5. **Scaling**
   - Streamlit Cloud auto-scales
   - Docker: Use Kubernetes or orchestration service
   - Consider separate model serving (TorchServe, KServe)

6. **Monitoring**
   - Set up application monitoring (DataDog, New Relic)
   - Track inference latency and error rates
   - Monitor resource usage

---

## Troubleshooting

### Port Already in Use
```bash
# Change port
streamlit run app.py --server.port=8502
```

### Model Loading Errors
```
FileNotFoundError: models/best_model_enhanced.pt not found
```
Ensure `models/` directory exists with required files:
- `best_model_enhanced.pt`
- `tokenizer_enhanced.pkl`
- `label_encoder_enhanced.pkl`

### Memory Issues
- Docker: Increase memory limit in docker-compose.yml
- Streamlit Cloud: Upgrade to paid tier
- Model size: Consider quantization if needed

---

## Performance Tips

1. **Model Caching**: Already implemented with `@st.cache_resource`
2. **Text Processing**: Preprocessing is optimized for speed
3. **Batch Processing**: CSV upload processes resumes sequentially
4. **Response Time**: Typical inference: 50-100ms per resume

---

## Next Steps

1. Choose deployment platform
2. Set up credentials/authentication
3. Configure monitoring
4. Test in staging environment
5. Deploy to production
6. Set up CI/CD pipeline

---

## Support

For issues or questions:
1. Check logs: `streamlit run app.py --logger.level=debug`
2. Verify all model files exist
3. Ensure Python version compatibility
4. Check GPU availability (optional, uses CPU fallback)
