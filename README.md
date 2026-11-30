# Water Analysis: Local Development
This is different than the deployed version. The deployed version is undergoing revisions.  

<img width="634" height="586" alt="Screenshot 2026-11-04 093915" src="https://github.com/user-attachments/assets/9f1b8624-46d3-4183-ade7-4cdaf6cc8da8" />

The Water Analysis software determines whether a body of water is potable for humans.
It uses an input stream/image submitted from the frontend (a website) to send the data to the backend.
Physical Features are given to a trained Residual Network where it classifies the potability of the water shown. 
After the backend analyzes the input, it returns a decision to the frontend for a user to view. 
There are also Feature Maps and Visuals for the user to understand the model's vision and focus with the stream shown. 

[![OctoCounts](https://api.octocounts.com/badge/Pavluck/Water_Analysis_LocalDev/branch/main)](https://octocounts.com/github/Pavluck/Water_Analysis_LocalDev/tree/main)
Badge Ref: https://octocounts.com/

# Project Setup and Run Instructions  
This project was bootstrapped with [Create React App](https://github.com/facebook/create-react-app)  

## Requirements  
This project requires Python with FLASK along with Flask-CORS for security measures   
Instruction on how to [install Python](https://wiki.python.org/moin/BeginnersGuide/Download)  

Make sure you have the following installed:
Python & Python Interpreter
node.js
pip for installing Python packages

## Configure for Python using Visual Studio Code  
1. Make sure you have the Python extension in VS Code (Visual Studio Code)
2. Make sure Python is installed on your Operating System
3. In VS Code, Hit CTRL+Shift+P 
4. When the drop down appears, select "Python: Create Enviroment"
5. When prompted, select "Venv" 
6. When prompted, select your latest Python version that is installed
7. Wait until configuration is complete
8. Upon completion, you can use the Python virtual enviroment by selecting at the top menu bar: "..." --> "Terminal" --> "New Terminal"
9. Install the necessary Python packages and dependencies described in the Dependencies section below

## Project Structure
frontend/  
└── Water Analysis Application # React Web App  
│ ├── App.js # React main page for routing  
| └── components/ # React components / react-router-dom  
| └── public # HTML
backend/  
└── Functions to train and feed user input to the AI  
| └── Residual CNN (AI/DL Model)
