module cache(input clk,start,first,input [10:0] observed,
             output hit,output [10:0] suggestion);
wire [25:0] pair;
candidates tables(clk,start,first,observed,hit,pair);
assign suggestion = pair[1:0]>pair[14:13] ? pair[12:2] : pair[25:15];
endmodule
