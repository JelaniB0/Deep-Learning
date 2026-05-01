#! /bin/bash
# Scores for different sections of the homework
#

test1=25
test2=25
test3=25
author_block=25

# Warn the caller if the Author or Netid fields are missing.
grep -P "Author:" hw01.py
if [[ $? -ne 0 ]]; then
    echo "Warning: Author field missing."
    echo "Your code must have a comment with the following:"
    echo -e "\tAuthor: your name"
    author_block=0
fi

grep -P "Netid:" hw01.py
if [[ $? -ne 0 ]]; then
    echo "Warning: Netid field missing."
    echo "Your code must have a comment with the following:"
    echo -e "\tNetid: your netid"
    author_block=0
fi

out=$(python3 hw01.py X1.pt Y1.pt)
if [[ "$out" != "Error is 0.00" ]]; then
    echo "Failed with X1 and Y1"
    test1=0
fi

out=$(python3 hw01.py X2.pt Y2.pt)
if [[ "$out" != "Error is 7.14" ]]; then
    echo "Failed with X2 and Y2"
    test1=0
fi

out=$(python3 hw01.py X3.pt Y3.pt)
if [[ "$out" != "Error is 0.99" ]]; then
    echo "Failed with X3 and Y3"
    test1=0
fi


echo "Score is $(( test1 + test2 + test3 +  author_block))"



