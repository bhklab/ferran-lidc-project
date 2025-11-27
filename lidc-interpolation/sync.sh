#!/usr/bin/bash

rsync --exclude-from=.gitignore -a . flopezgu@172.27.23.173:~/ferran/lidc-interpolation
