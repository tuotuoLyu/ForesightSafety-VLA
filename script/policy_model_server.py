import sys
import os
import subprocess
import socket
import json
import threading
import time
import random
import traceback
import yaml
from datetime import datetime
import importlib
import argparse
from pathlib import Path
from collections import deque

sys.path.append("./")
sys.path.append(f"./policy")
sys.path.append("./description/utils")
from envs._GLOBAL_CONFIGS import CONFIGS_PATH

import numpy as np
from typing import Any
import base64


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            if obj.dtype == np.float32:
                dtype = 'float32'
            elif obj.dtype == np.float64:
                dtype = 'float64'
            elif obj.dtype == np.int32:
                dtype = 'int32'
            elif obj.dtype == np.int64:
                dtype = 'int64'
            else:
                dtype = str(obj.dtype)
            return {
                '__numpy_array__': True,
                'data': base64.b64encode(obj.tobytes()).decode('ascii'),
                'dtype': dtype,
                'shape': obj.shape
            }
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def numpy_to_json(data: Any) -> str:
    return json.dumps(data, cls=NumpyEncoder)


def json_to_numpy(json_str: str) -> Any:
    def object_hook(dct):
        if '__numpy_array__' in dct:
            raw = base64.b64decode(dct['data'])
            return np.frombuffer(raw, dtype=dct['dtype']).reshape(dct['shape'])
        return dct
    return json.loads(json_str, object_hook=object_hook)


class ModelServer:
    def __init__(self, model, host='localhost', port=None):
        self.model = model
        self.host = host
        self.port = port
        self.server_socket = None
        self.running = False
        self.wait_interval = 10
        self.client_threads = []

    def start(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.settimeout(self.wait_interval)
        self.server_socket.listen(5)
        self.running = True

        print(f"🚀 Model server started on {self.host}:{self.port}")
        print("🔄 Server is waiting for client connections...")

        self._accept_connections()

    def stop(self):
        self.running = False
        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass
        for t in self.client_threads:
            t.join(timeout=1)
        print("🛑 Server has been stopped")

    def _accept_connections(self):
        while self.running:
            try:
                client_socket, addr = self.server_socket.accept()
                print(f"✅ Client connected from {addr}")
                t = threading.Thread(target=self._handle_client,
                                     args=(client_socket,), daemon=True)
                t.start()
                self.client_threads.append(t)
            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    print(f"⚠️ Error accepting connection: {e}")
                break

    def _handle_client(self, client_socket):
        with client_socket:
            while self.running:
                try:
                    len_bytes = client_socket.recv(4)
                    if not len_bytes:
                        print("🔌 Client disconnected")
                        break
                    msg_length = int.from_bytes(len_bytes, 'big')

                    chunks = []
                    remaining = msg_length
                    while remaining > 0:
                        chunk = client_socket.recv(min(remaining, 4096))
                        if not chunk:
                            raise ConnectionError("Incomplete data received")
                        chunks.append(chunk)
                        remaining -= len(chunk)
                    raw_msg = b''.join(chunks).decode('utf-8')

                    data = json_to_numpy(raw_msg)

                    cmd = data.get("cmd")
                    obs = data.get("obs")

                    method = getattr(self.model, cmd, None)
                    if not callable(method):
                        raise AttributeError(f"No model method named '{cmd}'")

                    result = method(obs) if obs is not None else method()
                    response = {"res": result}

                    resp_bytes = numpy_to_json(response).encode('utf-8')
                    client_socket.sendall(len(resp_bytes).to_bytes(4, 'big'))
                    client_socket.sendall(resp_bytes)

                except (ConnectionResetError, BrokenPipeError):
                    print("🔌 Client connection lost")
                    break
                except Exception as e:
                    err = f"Error handling request: {e}"
                    print(f"⚠️ {err}")
                    tb = traceback.format_exc()
                    error_resp = numpy_to_json({"error": err, "traceback": tb}).encode('utf-8')
                    client_socket.sendall(len(error_resp).to_bytes(4, 'big'))
                    client_socket.sendall(error_resp)
                    break


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    if not hasattr(envs_module, task_name):
        raise SystemExit("Task not found")
    return getattr(envs_module, task_name)()


def eval_function_decorator(policy_name, model_name, conda_env=None):
    module = importlib.import_module(policy_name)
    return getattr(module, model_name)


def get_camera_config(camera_type):
    cfg_path = os.path.join(os.path.dirname(__file__), "../task_config/_camera_config.yml")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError("Camera config file not found")
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if camera_type not in cfg:
        raise KeyError(f"Camera type '{camera_type}' is not defined")
    return cfg[camera_type]


def get_embodiment_config(robot_file):
    path = os.path.join(robot_file, "config.yml")
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main(usr_args):
    policy_name = usr_args['policy_name']
    port = usr_args.get('port')

    get_model = eval_function_decorator(policy_name, 'get_model')
    model = get_model(usr_args)

    server = ModelServer(model, port=port)
    thread = threading.Thread(target=server.start, daemon=True)
    thread.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🛑 Shutting down server...")
        server.stop()
        thread.join()


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, help='Port for ModelServer (optional)')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    parser.add_argument('--overrides', nargs=argparse.REMAINDER,
                        help='Override config values')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['port'] = args.port

    if args.overrides:
        it = iter(args.overrides)
        for key in it:
            val = next(it)
            cfg[key.lstrip('--')] = eval(val) if val.isnumeric() else val
    return cfg


if __name__ == '__main__':
    usr_args = parse_args_and_config()
    main(usr_args)
