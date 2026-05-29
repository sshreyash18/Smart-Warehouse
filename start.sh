#!/bin/bash
# Smart Warehouse Tracker - Startup Script
cd "$(dirname "$0")"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║       SmartWarehouse Tracker  v1.0               ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""
echo "  ► Dashboard:  http://localhost:8765"
echo "  ► QR Codes:   ./qrcodes/   (print ITEM-001.png)"
echo ""
echo "  Zones:"
echo "    LEFT half of webcam frame  = Zone A"
echo "    RIGHT half of webcam frame = Zone B"
echo ""
echo "  Press Ctrl+C to stop"
echo ""

python3 server.py