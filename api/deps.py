
from fastapi import HTTPException, Request


def get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def get_resources(request: Request):
    res = request.app.state.resources

    if res is None:
        raise HTTPException(
            503,
            "Model artefacts are not loaded. Run the training scripts "
            "(scripts/train.py, scripts/train_anomaly.py) and restart the API."
        )

    return res
