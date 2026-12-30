// Eight descriptors compacted in admission order. One push and one pop per edge.
// MODE 0 round robin, 1 longest, 2 longest with cap, 3 oldest admitted.
module dispatch #(parameter RESERVE=1, MODE=0)(
    input clk,input reset,input [1:0] req,input [9:0] id0,input [9:0] id1,
    input service,output [1:0] grant,output issue,output reg [9:0] job);
reg [9:0] data[0:7];
reg [3:0] n0,n1;
reg admit,turn;
reg [1:0] streak;
wire [3:0] total=n0+n1;
wire longest=(n0==n1) ? turn : n1>n0;
wire choose=(MODE==0 || (MODE==2 && streak==3)) ? turn :
            (MODE==3 ? data[0][9] : longest);
wire run=n0==0 ? 1'b1 : n1==0 ? 1'b0 : choose;
assign issue=!reset && service && total!=0;
wire room=!reset && (total<8 || issue);
wire a0=room && req[0] && (n0<8-RESERVE || (issue && !run));
wire a1=room && req[1] && (n1<8-RESERVE || (issue && run));
assign grant[0]=a0 && (!a1 || !admit);
assign grant[1]=a1 && (!a0 || admit);
reg [2:0] index;
integer j,i;
always @* begin
    index=0;
    for(j=7;j>=0;j=j-1)
        if(j<total && data[j][9]==run) index=j;
    job=issue ? data[index] : 0;
end
always @(posedge clk) begin
    if(reset) begin
        n0<=0; n1<=0; admit<=0; turn<=0; streak<=0;
    end else begin
        n0<=n0+grant[0]-(issue && !run);
        n1<=n1+grant[1]-(issue && run);
        if(issue) begin
            turn<=!run;
            streak<=(run==turn) ? 1 : (streak==3 ? 3 : streak+1);
            for(i=0;i<7;i=i+1)
                if(i>=index) data[i]<=data[i+1];
        end
        if(|grant) begin
            admit<=grant[0];
            data[total-issue]<=grant[0] ? id0 : id1;
        end
    end
end
endmodule
