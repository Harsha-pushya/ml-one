# Serves the trained TrustAudit Streamlit demo. Does not run the training pipeline.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -c "from pathlib import Path; req=['models/rf.joblib','models/xgb.joblib','models/audit_thresholds.joblib','models/probe_rf.joblib','models/probe_xgb.joblib','data/processed/train_medians.joblib','data/processed/scaler.joblib','data/processed/feature_engineering_stats.joblib','data/processed/model_medians.joblib','results/pipeline_complete.txt','results/dataset_summary.json']; miss=[p for p in req if not Path(p).is_file()]; raise SystemExit('Missing deploy artifacts: ' + ', '.join(miss) if miss else 0)"
RUN useradd --create-home --uid 1001 appuser && chown -R appuser:appuser /app
USER appuser
ENV PORT=8080 MPLBACKEND=Agg STREAMLIT_SERVER_HEADLESS=true STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/_stcore/health' % os.environ.get('PORT','8080'))"
CMD ["sh", "-c", "streamlit run app/app.py --server.address 0.0.0.0 --server.port ${PORT:-8080} --server.headless true --browser.gatherUsageStats false"]
