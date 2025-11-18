#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简单的本地Web服务器，用于查看训练结果报告
"""

import os
import http.server
import socketserver
import webbrowser
from pathlib import Path

# 设置端口
PORT = 8888

# 获取当前目录
current_dir = Path(__file__).parent

class MyHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """自定义HTTP请求处理器"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(current_dir), **kwargs)
    
    def end_headers(self):
        # 添加CORS头，避免跨域问题
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
        super().end_headers()

def main():
    """启动本地服务器并打开浏览器"""
    try:
        with socketserver.TCPServer(("", PORT), MyHTTPRequestHandler) as httpd:
            url = f"http://localhost:{PORT}/训练结果报告.html"
            
            print("=" * 60)
            print("🌶️  辣椒病害检测系统 - 训练结果报告服务器")
            print("=" * 60)
            print(f"\n✅ 服务器已启动！")
            print(f"📊 访问地址: {url}")
            print(f"🖥️  端口: {PORT}")
            print(f"\n💡 提示: 按 Ctrl+C 停止服务器\n")
            print("=" * 60)
            
            # 自动打开浏览器
            webbrowser.open(url)
            
            # 保持服务器运行
            httpd.serve_forever()
            
    except KeyboardInterrupt:
        print("\n\n🛑 服务器已停止")
    except OSError as e:
        if e.errno == 10048:  # 端口已被占用
            print(f"\n❌ 错误: 端口 {PORT} 已被占用")
            print(f"💡 请尝试:")
            print(f"   1. 关闭占用端口的程序")
            print(f"   2. 或直接访问: http://localhost:{PORT}/训练结果报告.html")
        else:
            print(f"\n❌ 错误: {e}")

if __name__ == "__main__":
    main()

