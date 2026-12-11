#include <iostream>
#include <random>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <unordered_map>
#include <string>
#include <array>

using namespace std;

unordered_map<char, int> CharacterTokens;
vector<char> TokensToCharacter;
string book;

vector<int> BookTokens;

void TokenizeBook(){
	for (char character : book){
		auto token = CharacterTokens.find(character);

		if (token != CharacterTokens.end())
		{
			BookTokens.push_back(token->second);
		}
	}
}

void AssigningCharTokens()
{
    int index = 0;

    for (char character : book)
    {
        if (CharacterTokens.find(character) == CharacterTokens.end())
        {
            CharacterTokens[character] = index;
            TokensToCharacter.push_back(character);

            index++;
        }
    }
}

string Decoding(const vector<int>& tokens){
    string decoded;

    for (int token : tokens){
        decoded += TokensToCharacter[token];
    }

    return decoded;
}

void ReadingTrainingText()
{
    ifstream my_file("training.txt");

    if (!my_file.is_open()) {
        cerr << "Error: Could not open the file." << endl;
        return;
    }

    book.assign(
        (istreambuf_iterator<char>(my_file)),
        istreambuf_iterator<char>()
    );

    my_file.close();
}

int main()
{

	const int ContextLength = 8;
	
    ReadingTrainingText();
    AssigningCharTokens();
	TokenizeBook();
    Decoding(BookTokens);

	array<int, ContextLength> input;
	array<int, ContextLength> target;

	cout << "Vocabulary size: " << CharacterTokens.size() << endl;
    cout << "Book token count: " << BookTokens.size() << endl;

    int n = static_cast<int>(BookTokens.size() * 0.9);
    vector<int> trainingData(BookTokens.begin(), BookTokens.begin()+n);
    vector<int> valData(BookTokens.begin()+n, BookTokens.end());

    vector<int> x(trainingData.begin(), trainingData.begin() + ContextLength);
    vector<int> y(trainingData.begin() + 1, trainingData.begin() + ContextLength + 1);

    for(int i; i < ContextLength; i++){
        vector<int> context(x.begin(), x.begin()+i+1);
        int target = y[i];

        cout << "When Input is [ ";
        for(int token : context){
            cout << token << " ";
        }
        cout << "] The Target is " << target << endl;
    }

    return 0;
}
