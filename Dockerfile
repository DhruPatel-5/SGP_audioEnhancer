# 1. Start with the standard, full Python 3.10 image
FROM python:3.10

# 2. Set the working directory where HF puts your files
WORKDIR /home/user/app

# 3. Install system-level packages (git is needed by setup.py, ffmpeg by the app)
RUN apt-get update && apt-get install -y git ffmpeg

# 4. Upgrade pip
RUN pip install --upgrade pip

# 5. Install the project in a standard way
# This tells pip to look for setup.py in the current directory (.),
# read all dependencies (like torch), and install them.
RUN pip install .

# 6. Expose the correct port
EXPOSE 7860

# 7. Set the server name (good practice)
ENV GRADIO_SERVER_NAME="0.0.0.0"

# 8. Run the app, specifying the full path to the Python executable
# This ensures we use the *exact* python that pip installed torch for.
CMD ["/usr/local/bin/python", "app.py"]