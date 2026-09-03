"""
HELIX V2X Messaging Simulator
==============================
Python simulator for constructing SAE J2735-compliant V2X messages
(Basic Safety Message / Signal Request Message) for the HELIX emergency
vehicle path-clearing project.

This package is designed to run standalone on a desktop/Colab/Streamlit
environment today, with a 1:1 field mapping to SAE J2735 so it can be
ported to C++ on the ESP32 later with minimal redesign.

Standards referenced:
- SAE J2735 (V2X Communications Message Set Dictionary) - BSM, SRM structures
- NTCIP 1218 (Signal Control and Prioritization / Priority Request Server)
- USDOT Connected Vehicle Reference Implementation Architecture (CVRIA)
"""

__version__ = "1.0.0"
