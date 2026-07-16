"""Application entry point.

Loads settings and runs uvicorn with the app factory.
"""
from kimi_gateway.app import create_app

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=app.state.settings.host,
        port=app.state.settings.port,
        reload=False,
    )
